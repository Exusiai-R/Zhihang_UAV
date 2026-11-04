# P0–P2 实施与验收记录

更新时间：2026-07-20

本文件记录团队工作空间的 P0–P2 实现。所有源码、配置、日志和 bag 均位于
`zhihang_team_ws`；PX4、XTDrone、官方 world、launch、目标运动和评分文件未被
修改。除 `tools/offline_eval/truth_sampler_node.py` 外，生产代码不读取 Gazebo
真值；该工具必须使用令牌 `EVALUATE_BAG_ONLY`，且真值只写入隔离 bag。

## P0：工程与证据基线

- 工作空间已建立本地 Git 基线，飞行前强制 clean worktree。
- 飞行记录升级为 schema v2，分别保存完整时段和 armed 时段的 control-loop、
  setpoint P50/P95/max。统计使用固定 0.1 ms 分箱、覆盖至 2000 ms 的常量内存流式
  直方图，计数和最大值精确、分位数取保守的分箱上沿；不再因长航时超过 100000
  个样本而失效，非法值或超出统计契约仍立即 fail-closed。
- 任务被接受前不创建空运行目录；`run_manifest.json` 使用原子、不可覆盖写入，
  记录 commit、dirty 状态、模型/配置/launch/官方入口 SHA256 和有效参数。
- 普通启动至少保留 8 GiB，资格/录包启动至少保留 12 GiB；输出根禁止越出团队
  `output`，也拒绝符号链接逃逸。
- schema v1 仅能显式作为历史审计输入，不能通过当前资格判定。
- `zhihang_runtime_common/WallPeriodicTask` 统一用 `time.monotonic()` 驱动感知、定位、
  融合、pipeline health 和 fleet 安全心跳；即使 `/clock` 冻结，也不会把旧的
  `ready=true` 无限保留。周期任务异常和节点 shutdown 均先锁存 `ready=false`，
  再执行有界线程回收。

## P1：单机资格与故障恢复

入口：

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
python3 scripts/run_single_uav_qualification.py --dry-run
python3 scripts/run_single_uav_qualification.py --repeat 3
```

资格 runner 每轮冷启动官方 GUI 仿真，启用独立 watchdog、完整感知链和精确推理
帧 JPEG 证据，录制 LZ4 bag，并要求 `COMPLETE + armed=false + ON_GROUND` 后才
清理。清场必须连续 3 秒取得近同时的 `connected + disarmed + ON_GROUND`，且任务
启动尝试后还必须同时证明 `COMPLETE/ABORTED` 和
`arm_transaction_pending=false`。取证由一个独立进程保持三条长期 ROS 订阅；按官方
GUI 低 RTF 下的实际发布节拍，State、ExtendedState、团队状态的 monotonic 年龄分别
限制为 6/4/2.5 秒，接收跨度不超过 6 秒，并要求每条必需流至少收到两帧。任一回调
中的不安全状态会立即打断连续窗口，避免重复启动 `rostopic` 造成假阴性或漏掉瞬态。
实测最大墙钟间隔分别为 5.02/1.32/0.79 秒（终局 State 最大 4.12 秒），因此最终
短证明窗口为 12 秒，仍保留独立的 180 秒返航恢复窗口。
若 180 秒恢复窗口内无法满足，只停止不参与控制
的 bag，保留 mission/watchdog 和官方仿真并写出
`AIRBORNE_STACK_PRESERVED.txt`。官方启动超时/失败后每次都先执行有界 stop，子进程
关闭使用 `SIGINT → SIGTERM → SIGKILL`，清理结果不确定时禁止继续冷启动重试。

故障注入位于 `tools/fault_injection/`，覆盖：

1. 地面 detector 缺失，启动必须被拒绝；
2. 地面竞争 setpoint 发布者仅注册、不发布，启动必须被拒绝；
3. 空中 detector 退出，任务应返航、降落、上锁；
4. 空中 mission 退出，watchdog 应先 LOITER 后 LAND。

故障工具使用固定 case、固定节点白名单和两级精确令牌。任何空中或陈旧遥测状态
都禁止结束 team stack。

ARM 发布被建模为不可回滚事务。首个 ARM 消息发送后，核心进入可观测的
`ARM_ACK_HOLD`，禁止重复 ARM；当前 `armed=false` 不能被误当成明确拒绝。超时、
硬健康故障或 fleet RETURN 会进入不可恢复的 failsafe，迟到的 armed 回执只能触发
LOITER/LAND，绝不能恢复 TAKEOFF。未决 ARM 事务禁止写终局 summary，安全位姿则
持续刷新到团队控制话题。

## P2：三机完整覆盖

生产入口为 `zhihang_single_uav/launch/three_uav_system.launch`。所有控制、watchdog、
route adapter、fleet manager 和调试参数默认关闭；只有 campaign runner 会同时提供：

- `DISPATCH_STANDARD_VTOL_FLEET_012`；
- `ARM_STANDARD_VTOL_0/1/2`；
- `GUARD_STANDARD_VTOL_0/1/2`；
- `ADAPT_STANDARD_VTOL_0/1/2`。

固定计划把 1800 m × 1800 m 有效区域按 Y 方向分成三条 600 m 带，每机 8 条
75 m 间距往复航线，搜索高度 26 m；uav0/uav1/uav2 转场高度分别为 34/30/38 m。
每个离散步长不超过 50 m，每机计划长度 14605 m，3 m/s 纯搜索约 81.14 仿真分钟。
计划 ID 和 SHA256 为：

```text
p2-full-coverage-v1-f04efa2c3bd4eb8a
f04efa2c3bd4eb8ac58e0e8660a93ff807650f9811851de924a30211d2823c32
```

调度采用 `stage → commit → release` 两阶段屏障，起飞和降落顺序均为
uav1 → uav0 → uav2。任一故障触发全队协调返航，不做空中重分配。返航时三机先
进入各自高度层的 `RETURN_TO_HOLD`。任意中途返航都会以当前实测位姿为起点，先
升至 30/34/38 m 审计层，再经 x=80 m 公共走廊到 x=40 m 等待点；动态走廊容量
有界且每段不超过 50 m，不会触发 60 m setpoint 跳变保护。只有到达返航等待点后才进入
`WAIT_LAND_CLEARANCE`，随后按顺序逐机回到出生点；短暂服务调用失败会重复发送
RETURN 或降落许可，避免单机遗漏。RETURN/LAND_CLEARANCE/HOLD/RESUME 均按
状态做幂等收敛；RPC 超时会回滚本地事务标记，不能永久卡死。感知故障在返航阶段
继续锁存资格失败，但不阻断仍然安全的顺序降落；空中硬故障、陈旧/断连状态或非终局
地面标志仍禁止放行下一架。三机 RETURN/CANCEL 服务并发 fanout，慢首机不会串行
拖延其余两机。水平/垂直冲突策略为：50 m 告警、30 m HOLD、恢复到
50 m 后 RESUME、15 m 触发全队 RETURN（仅在垂直间隔小于 3 m 时生效）。

中央感知只创建一个 ONNX Runtime Session 和一个 worker，三路相机使用 latest-only
公平调度，总队列最多 3 帧、总推理率 5 Hz、过期阈值 0.75 s。每路 detector、
localizer、pipeline health 独立发布；融合使用 1.5 s event-time watermark，同一时间
三机证据只计一个时间 epoch，避免错误地一次确认目标。

每次 fleet start 具有 85 秒统一 monotonic 事务截止，外层 runner RPC 为 90 秒；
地面软就绪丢失使用固定、不随对象或原因变化而续期的 15 秒窗口。它们覆盖 prearm
hold、STAGE、COMMIT 和首架 RELEASE，硬故障仍立即失败。RETURN、shutdown 或墙钟任务故障可先于 operation lock
请求取消；每个外部副作用边界都会复核取消 epoch。单机 adapter 同样给 release
建立 epoch，并在证据初始化期间报告 `RELEASE_PENDING`。因此 RPC 超时后的迟到
release 不能在管理器已经返航/取消后再进入 PRESTREAM。调度器也不再把 release
结果未知后的 `WAIT_READY` 作为终局地面证明。

低算力 GUI 的地面估计器会在前机起飞时产生持续垂直振荡。初始放行仍须连续满足
`xy<=0.05 m/s、|z|<=0.03 m/s` 两秒和三维漂移 `<=0.05 m` 四秒；仅在上述门已经
锁存、land detector 新鲜为 `ON_GROUND` 且三维漂移仍在 `0.20 m` 退出包络内时，
垂直速度退出带才允许到 `0.15 m/s`，普通退出带仍为 `0.10 m/s`。顺序起飞在前机
高于 home 12 m 后允许下一机进入 RELEASE，此值仍为独立 3 m critical 垂直门的
四倍。RELEASE 完整复核预检后，把退出包络锚点重置到当前落地位姿，避免数分钟前
的初始 settling 锚点在 PRESTREAM 中制造假失败。

## P2 evidence runner

```bash
python3 scripts/run_three_uav_p2_campaign.py --dry-run
python3 scripts/run_three_uav_p2_campaign.py
python3 scripts/run_three_uav_p2_campaign.py --pilot-wall-sec 10 \
  --smoke-return-after-sim-sec 60
```

runner 在任务放行前执行 60 秒实际 byte-rate/RTF 采样；若预计跑完后不能保留
8 GiB，则在地面拒绝起飞。team bag 不包含原始图像和任何 Gazebo 真值；truth bag
只包含 `/team/offline_eval/target_truth`。结束后生成 SHA256 manifest，并离线计算：

- 六类静目标完整数、定位 median/P90、重复率和漏合并率；
- `suv_camo`、`person_red` 动态目标 ID switch 和 fragmentation；
- 三路 `sync_valid` 比例和 pose-match-gap P95；
- team/truth bag 话题隔离、单调时间和时间重叠。

默认门限见 `tools/offline_eval/config/p2_acceptance.yaml`。长航时在本虚拟机可能持续
数小时；中止或故障时，只有三机均有连续新鲜的上锁/ON_GROUND 证据才允许清理。
连续窗口内 MAVROS State 年龄不得超过 1 秒、ExtendedState 不得超过 2 秒；一旦
fleet start RPC 被尝试，还必须同时取得三路新鲜 adapter 状态
`COMPLETE/ABORTED + arm_transaction_pending=false`（纯地面取消只接受管理器明确的
`FAILED_GROUNDED + WAIT_READY + arm_request_published=false`）。因此冻结的旧地面样本
或未决 ARM 窗口都不能关闭控制栈。
smoke 模式必须分别获得三机新鲜 airborne 证明后才开始返航计时，且永久标记为
非资格证据。runner 会先拒绝 `failure_latched=true`，再判断 `COMPLETE`；离线评估
退出码为零仍不够，还必须复核 report schema、十项布尔检查、run ID 和两份 bag
SHA256。

## 已执行的自动验证

```text
catkin build: 8/8 packages succeeded
catkin test aggregate: 339 tests, 0 failures
zhihang_single_uav: 165 tests, 0 failures
zhihang_fleet_manager: 79 tests, 0 failures
zhihang_perception_runtime: 38 tests, 0 failures
zhihang_target_fusion: 43 tests, 0 failures
zhihang_perception_dataset: 10 tests, 0 failures
zhihang_runtime_common: 4 tests, 0 failures
offline evaluator pure tests: 8 tests, 0 failures
P1 fault campaign pure/static tests: 13 tests, 0 failures
P2 campaign pure/runner tests: 29 tests, 0 failures
```

ROS 回归包含单机完整起飞—巡航—返航—降落—上锁 E2E、watchdog failover、
shadow 默认无控制发布者、fleet 两阶段事务、冻结 `/clock`、hung RPC、同步 prearm
硬故障、并发 RETURN 取消 start、中央真实 ONNX 契约和三路融合乱序契约。

## P2 GUI 实景 smoke 验收

提交 `d908df0100a08121b1a147e4f9cdf06288df9e63` 已完成真实 GUI 三机 smoke：

```text
output/p2_campaigns/20260720T211818Z/campaign_report.json
status: SMOKE_COMPLETE_NON_QUALIFYING
smoke_operational_passed: true
smoke_airborne_uavs: [0, 1, 2]
smoke_all_airborne_at_sim_sec: 1196.195
smoke_return_requested / accepted: true / true
fleet_terminal_complete: true
grounded_cleanup_proof: true
official_environment_may_exist: false
```

状态序列为 `WAITING_READY → RELEASING → ACTIVE → RETURNING → COMPLETE`，所有
阶段 `failure_latched=false`；三机均生成关闭的 summary/manifest，按 1→0→2 顺序
降落、上锁，随后取得连续地面证明并自动清理。team bag SHA256 为
`7f56412b1925d5b48da98af08a64b2ca66eea36882f08f2d7178d95384064663`。报告顶层
`passed=false` 是 smoke 永久不可冒充完整资格的预期语义，应以
`smoke_operational_passed=true` 验收本次短程实飞。

## 尚需实景证据

- 当前提交已有三机名义 smoke 实飞证据，但尚未执行约 81 分钟仿真搜索的完整 P2
  长航时与离线评分验收；短程 smoke 不能替代完整 P2。故障注入按用户指令在本阶段
  跳过，不能宣称已有真实故障注入资格证据。
- Fleet manager 当前没有由三架 adapter 独立监督的租约。manager 硬崩溃/单向 ROS
  分区属于下一轮故障注入和冗余协调设计项；名义 smoke 通过不能证明该故障已闭环。
- 30/34/38 m 名义高度层间隔为 4 m，而 critical 垂直阈值为 3 m。不得静态放宽
  碰撞阈值；P2 smoke 必须统计返航等待阶段的实际最小值和 P5，若裕量不足，应扩大
  高度层间距并重新冻结计划/哈希。
- P2 只实现标准垂直起降多旋翼模式；固定翼转换与高速覆盖属于 P3，未混入本阶段。
