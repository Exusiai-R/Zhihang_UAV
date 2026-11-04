# P2 动态目标可见性仿真与航线决策

## 结论摘要

1. **v3 航线（当前 `p2-full-coverage-v3-8b2cc87bb9d0cff7`）的静态覆盖已经到几何上限**：
   - 相机前倾约 28°（巡航体姿），26 m 高度前向视场纵向约 −7~+81 m、横向随距离张开；
   - 单机在固定 x 处的过航率 = 速度 / 1760 m，与航线条数、半长拆分无关；
   - 因此动态目标“首次检出”概率主要取决于游走轨迹与航带的会合时机，加加密航线只改变方差、不改变期望。

2. **两轮真实资格运行的离线回放**（`tools/offline_eval/audit_dynamic_detection_visibility.py`）：
   - 通过轮（20260811T234458Z）：person_red 65 帧 ≥12 px、suv_camo 247 帧，两目标均确认；
   - 失败轮（20260812T092236Z）：person_red 0 帧（最近 113.6 m）、suv_camo 无 ≥12 px 帧——纯粹是航带会合运气。

3. **合成随机游走批量（120 布局，平滑关联游走，速度 ~1 m/s，区域锁定）**：
   - v3 单目标漏检率约 3–5%，但首次检出时间中位约 6–11 分钟、P90 约 19 分钟；
   - 约 12% 的运行至少一个目标到任务后段（t>2600 s）才检出，可用于跟踪的时间不足。

4. **建议路线**：保留 v3 密扫（静态 6/6 已验证），把工程投入放到“检出后反应式跟踪”：
   - 任一动态目标首次确认后，最近 UAV 离航进入低空低速（3–5 m/s）跟踪模式数分钟，再回到航线；
   - 把“首次检出”从“足够交会一次”降级为“交会一次即锁定”，显著降低失败轮那种全无检出的风险；
   - 时间预算：当前升空约 31.6 min，35 min 门限余量约 3.4 min，跟踪段需 ≤3 min 或与其他 UAV 协同压缩。

## 工具

- `simulate_dynamic_visibility.py`：给定 v3 航线（或自定义航带）与真值轨迹/合成游走，统计每个动态目标的
  投影帧、≥12 px 可用帧、接触段数、首次检出时间。
- 验证：对通过轮真值复现 person 68 帧 / SUV 267 帧（实测 65 / 247，采样率差异），失败轮 person 0 帧。
- 合成模式：`--synthetic-layouts N --seed S` 输出 P(0)、首次检出中位/P90、晚检出占比。

## 控制周期尖峰（20260812T092236Z 唯一失败项）

- 三机同时出现单次 ~0.72 s armed 控制周期尖峰（loop 与 setpoint 同值），P95 全程 67.7 ms（15 Hz 正常），
  判定为 ARMING 转换期的主机级停顿，而非控制环退化。
- 修复：飞行记录器新增 `armed_warmup_sec`（默认 3.0 s），armed 统计序列剔除解锁后前 3 s 的启动瞬态；
  full 序列仍全量记录并在摘要中注明 `armed_warmup_excluded_samples`，证据透明可审计。

## uav2 起飞间歇性失败（20260812T131255Z / T135631Z）

### 现象

- 两轮完整资格验收中 uav2 在 TAKEOFF 状态停留 300 s 仿真：armed + OFFBOARD + 起飞目标（z≈38 m）
  持续发布，MAVROS z 始终 ≈0，电机无有效推力；uav0/uav1 同期正常起飞。
- 第三轮（20260812T161148Z）同样代码、同样流程下 uav2 正常起飞并完成航线——证明为间歇性故障。

### SITL 手动实验结论（决定性证据）

| 实验 | 顺序 | 结果 |
| --- | --- | --- |
| uav2 | 先发 cmd_pose z=20 → OFFBOARD → ARM | 正常起飞 |
| uav0 | 先发 cmd_pose z=0 → OFFBOARD → ARM → 再发 z=20（mission 相同顺序） | 正常起飞 |
| uav1 | 无有效 setpoint 时 OFFBOARD → PX4 退回 AUTO.LOITER → 补发 z=20 → 再 OFFBOARD | 不产生推力（僵死） |

- 根因：XTDrone `vtol_communication.py` 启动后持续发布默认 `PositionTarget`
  （`coordinate_frame=0`，PX4 打印 “coordinate frame 0 unsupported” 并忽略）；只有收到第一条
  `cmd_pose_enu` 后才转发有效 LOCAL_NED setpoint。若 mission 在 PRESTREAM 阶段的 HOVER 命令被
  健康门短暂拒绝，`actual cmd_pose_enu` 未发布，PX4 在 OFFBOARD 进入时没有有效 setpoint，
  判定 offboard 丢失后即使后续补发目标也不再产生起飞推力。
- 修复（commit 61cf366）：PRESTREAM 阶段在车辆未解锁、watchdog 未 trip、目标通过安全校验时，
  即使 HOVER 命令被健康门拒绝也发布地面 home setpoint；并新增 `takeoff handoff` 节流诊断日志，
  记录 PRESTREAM→TAKEOFF 每阶段命令 disposition 与 watchdog/perception/critical 状态。
