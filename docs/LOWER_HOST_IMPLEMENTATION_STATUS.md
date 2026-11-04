# 下位机实施状态与下一步

文档状态：单机资格通过、三机影子控制面基线  
日期：2026-07-19

## 0. 2026-07-19 资格结论

- 官方 GUI 三机场景中，uav0 在 ONNX 感知、定位、融合和统一健康门全部开启时完成 `5/5` 航点；
- 完整终态为 `RETURNING -> LANDING -> LANDED_WAIT -> DISARMING -> COMPLETE`，最终 `armed=false + ON_GROUND`；
- 资格记录：`output/flight_qualification/20260719T072934Z_uav0_92499`；
- 自动资格分析 `passed=true`，无 failure、无 warning；
- 控制循环 P95 `67.38 ms`、最大 `80.21 ms`；设定点 P95 `67.35 ms`；
- 256 条有效飞行记录，`dropped_events=0`、`write_errors=0`；
- 感知健康在全部 256 条飞行记录中均为 `READY`；
- 全工作空间回归在本轮三机影子功能加入前为 170 项零失败；最新总数见本节后文自动测试；
- 三机命名空间和安全影子启动已实机联调，三个团队任务节点对官方控制话题均无发布器；
- 新增舰队监控、状态陈旧检测、故障宽限、最小负载重分配和恢复不抢占。默认仍为 `MONITOR_ONLY`，不产生可执行任务。

## 1. 本轮结论

下位机已从“只有单机飞控”推进到可启动的单机 shadow 感知闭环：

```text
Gazebo uav0 camera
-> latest-only ONNX Runtime 检测
-> CameraInfo + MAVROS pose 时间对齐
-> MAVROS local 到比赛 world ENU 标定
-> 射线/地面求交
-> 每帧世界观测批次（含空帧）
-> 静态三帧融合 + 动态常速度 EKF
-> 团队内部轨迹快照
```

感知链路不订阅目标真值、不发布官方评分消息。单机控制只有三重显式授权后才创建官方控制发布器；三机协同当前仅开放无控制发布器的影子监控，正式三机控制和官方评分仍保持禁用。

## 2. 已完成内容

### Phase 0：规则与模型契约

- 固定八类别顺序及 0–5 static、6–7 dynamic；
- 修正离线粗标签中 `suv_camo` 的错误静态映射；
- 固定 n ONNX 文件名、SHA、输入输出形状、数据类型和类别元数据；
- production-boundary 测试覆盖源码、脚本、launch、config 和 manifest；
- 正式感知包禁止依赖 `gazebo_msgs` 和离线数据包。

### Phase 1：实时检测

- centered letterbox 960、BGR→RGB、NCHW FP32；
- 原生 ONNX Runtime CPU session；
- 单槽最新帧、过期帧丢弃、5 Hz start-to-start 限频；
- 模型/输出非法时 fail-closed；
- 1 Hz/5 Hz 诊断字段覆盖 FPS、三阶段耗时、帧龄、队列、覆盖、RSS 和错误；
- 相机或推理输出中断 1 秒内 `ready=false`；
- worker Event + 有界 join，感知退出不牵连飞控。

### Phase 3：时间同步与定位

- 10 秒位姿环形缓冲；
- 平移插值和 quaternion SLERP；
- 同步批次显式携带 `sync_valid` 和 pose gap；
- 内参取 CameraInfo，固定外参取官方 SDF；
- 校验 camera frame、pose frame、uav_id、模型 SHA 和图像尺寸；
- 世界坐标输出 Header 为 `map`；
- MAVROS local 原点由官方出生位姿和上锁静止自机样本标定。

### Phase 4：融合基线

- 每检测帧发布一个 `WorldObservationArray`，允许空帧；
- 静态同类一对一距离门控、信息融合、至少 3 帧确认；
- 动态 class 6/7 常速度 EKF、马氏门控、一对一关联、3 帧确认、3 帧 coasting；
- `TargetTrackArray` 带世界 Header、位置协方差和明确状态常量；
- ROS 合成测试覆盖确认、空帧 miss 和 coasting。

### 部署安全

- 新增 `team-shadow` 子命令；
- 每次启动 team shadow 前清理旧 runtime/localizer/fusion worker；
- ORT 节点强制使用 Python 3.8 venv，不受 catkin relay 系统 shebang 影响；
- 普通 start/stop/restart 要求三机 `connected=true + armed=false + ON_GROUND`；
- `--force-stop` 仅用于仿真卡死；
- 团队 roslaunch 日志写入本次 run 的 `ROS_HOME`；
- shadow 初始化失败只清理团队节点，不关闭官方仿真和飞控。

## 3. 实测证据

### 10 分钟 GUI 长稳

报告：`output/benchmarks/runtime_gui_uav0_20260718.json`

| 指标 | 实测 | 门槛 |
|---|---:|---:|
| 墙钟 output FPS P10 | 3.329 Hz | >= 3 Hz |
| output FPS median | 3.840 Hz | 参考 |
| inference median | 136.7 ms | 参考 |
| inference P95 | 227.9 ms | 参考 |
| frame age P95 | 84 ms | <= 500 ms |
| ready fraction | 100% | >= 99% |
| queue depth max | 1 | <= 1 |
| RSS start/end | 380.7 / 377.7 MiB | 增长 <= 50 MiB |
| conversion errors | 0 | 0 |
| timestamp regressions | 0 | 0 |

### 现场接口与坐标

```text
CameraInfo: 1280x720
fx=fy=369.502083, cx=640, cy=360
camera frame: camera_link
pose frame label: map（内容为 MAVROS estimator-local ENU）
uav0 official spawn XY: (2.3, 8.0)
calibrated self world XY: (2.304, 8.003)
last observed pose bracket gap: ~25 ms
```

### 自动测试

```text
catkin_test_results build --all
Summary: 179 tests, 0 errors, 0 failures, 0 skipped
```

覆盖数据集回归、模型契约、letterbox、真实 ONNX ROS 冒烟、断流 ready、坐标标定、插值、投影、静态聚类、动态 EKF、ROS 批次接口、单机飞控和 watchdog。

## 4. 标准启动与检查

```bash
cd /home/exusiai/Desktop
./deploy_zhihang.sh start
./deploy_zhihang.sh team-shadow
```

检查：

```bash
source /opt/ros/noetic/setup.bash
source /home/exusiai/Desktop/zhihang_team_ws/devel/setup.bash

rostopic echo -n 1 /team/perception/uav0/status
rostopic echo -n 1 /team/localization/uav0/status
rostopic echo -n 1 /team/fusion/status
```

必须看到：

```text
perception ready=true
localization calibration_ready=true
localization sync_ready=true
fusion processed_batches>0
```

飞行任务仍独立启动，不能把 runtime 包含进 mission/watchdog 进程。停止前必须完成返航、降落和上锁：

```bash
cd /home/exusiai/Desktop
./deploy_zhihang.sh stop
```

## 5. 尚未完成及风险

1. 单机固定航线全负载闭环已经通过，但尚未用离线真值统计航线内的检测召回和世界坐标误差；飞行通过不等于感知精度验收。
2. 尚未使用离线真值工具统计多高度/姿态下的 Median/P90 XY；生产节点本身仍禁止真值。
3. 当前地面模型固定 `z=0`，未处理非平坦地形。
4. 世界原点标定依赖团队节点在起飞前、上锁落地状态启动；部署脚本已建立门禁，但手工绕过 launch 仍可能误标定。
5. 动态 EKF 和静态门限只通过合成测试，需用真实飞行 bag 调参。
6. 三机目前只有无控制影子层；不得直接复制三个 960 ONNX session，也不得把影子 assignment 直接接到飞控。
7. 官方 first-message 评分适配器尚未创建，当前内部结果绝不能 remap 到官方评分话题。

## 6. 下一阶段开发顺序

### P0：单机飞行 shadow（已完成）

1. 按标准顺序启动 GUI、team shadow、watchdog 和单机任务；
2. 附加开发 bag 记录 camera、CameraInfo、local pose、检测、定位批次、融合和三类 status；
3. 完整跑固定航线，必须以 `COMPLETE + armed=false + ON_GROUND` 结束；
4. 比较感知开启前后的 setpoint 频率、实时因子和状态机超时；
5. 统计目标出现帧、八分类召回、拒绝同步批次和轨迹确认率。

### P1：离线定位标定

仅在 `tools/offline_eval/` 读取 bag 和开发真值，生成：

```text
按高度/姿态/类别的 XY error
Median <= 3 m
P90 <= 8 m
pose gap P95 <= 50 ms
```

根据结果调整外参、ground_z 和协方差，不把真值依赖带回生产包。

### P2：融合参数与主动复查

- 基于真实 bag 标定 static gate、dynamic process noise 和 confidence 阈值；
- 验证两个同类近邻、交叉轨迹、短遮挡和空帧 miss；
- 输出低置信/大协方差复查候选，但暂不改变飞行控制。

### P3：评分 shadow

只有 P0–P2 达标后才创建 `zhihang_score_adapter`。默认禁用官方发布，只验证固定数组、容量、时间戳、空槽和一次性 latch。

### P4：三机（影子控制面已完成第一阶段）

单机命名空间、三机安全影子启动、覆盖条带算法和故障重分配逻辑已经参数化并测试。下一步仍需完成单一 ORT session 对三机 latest frame 的公平调度、现场边界审计配置、冲突时空约束和逐机资格门；不得启动三个独立 960 session。
