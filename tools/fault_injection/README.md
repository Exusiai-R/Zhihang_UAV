# P1 单机故障注入 Campaign

该工具只用于开发阶段验证团队单机控制栈。它不会启动、停止或修改官方
PX4、XTDrone、Gazebo、目标运动和评分组件，也不读取 Gazebo 真值。

## 安全约束

- 无 `--case` 时不执行；执行时必须提供完全匹配的 campaign 授权令牌。
- 两个空中用例还需要第二个独立的空中授权令牌。
- 只能终止 `/perception_runtime_uav0` 或 `/zhihang_single_uav`，没有任意
  PID、节点名或话题参数。
- 竞争 setpoint 用例只注册发布者，不发送任何 Pose 消息，并且只在地面执行。
- 每个用例使用独立的团队 roslaunch 进程组。只有连续 3 秒收到新鲜的
  `connected=true + armed=false + ON_GROUND` 后才会停止该进程组。
- 空中用例的启动服务一旦接受，即锁闭清理权限；即使紧接着的一帧仍显示地面，
  也必须等到后续完整恢复验证通过，避免延迟 ARM 命令竞态。
- 若空中恢复超时、遥测丢失或被 Ctrl-C，脚本会故意保留任务节点和 watchdog，
  不会调用 `deploy_zhihang.sh stop`。此时不得清理仿真进程。
- 要求干净 Git 提交、指定 ONNX 模型哈希和至少 12 GiB 可用空间。

## 前置步骤

先从干净环境启动带 GUI 的官方仿真，但不要启动其他团队控制器：

```bash
cd /home/exusiai/Desktop
ZH_QUALIFICATION_RUN=true ./deploy_zhihang.sh start

source /opt/ros/noetic/setup.bash
source /home/exusiai/Desktop/zhihang_team_ws/devel/setup.bash
cd /home/exusiai/Desktop/zhihang_team_ws
```

确认 uav0 为 `connected=true`、`armed=false`、`ON_GROUND`，且工作树干净。

## 推荐执行顺序

先逐项执行地面用例：

```bash
python3 tools/fault_injection/run_p1_fault_campaign.py \
  --case ground-perception-missing \
  --authorization RUN_P1_FAULT_CAMPAIGN_UAV0

python3 tools/fault_injection/run_p1_fault_campaign.py \
  --case ground-competing-setpoint \
  --authorization RUN_P1_FAULT_CAMPAIGN_UAV0
```

人工确认地面结果后，再逐项执行空中用例：

```bash
python3 tools/fault_injection/run_p1_fault_campaign.py \
  --case air-perception-exit \
  --authorization RUN_P1_FAULT_CAMPAIGN_UAV0 \
  --airborne-authorization ALLOW_P1_AIRBORNE_TEAM_NODE_TERMINATION_UAV0

python3 tools/fault_injection/run_p1_fault_campaign.py \
  --case air-mission-exit \
  --authorization RUN_P1_FAULT_CAMPAIGN_UAV0 \
  --airborne-authorization ALLOW_P1_AIRBORNE_TEAM_NODE_TERMINATION_UAV0
```

在全部单项已通过后，才可使用 `--case all`。`--describe` 仅显示契约，不访问
ROS 图，也不需要授权。

预期结果：

- perception 缺失：地面启动请求被拒绝；
- 竞争 setpoint：只注册 `/xtdrone/standard_vtol_0/cmd_pose_enu` 发布者，启动请求被拒绝；
- 空中 perception 退出：任务进入 `RETURNING`、`LANDING`、`COMPLETE`；
- 空中 mission 退出：watchdog 依次进入 `TRIPPED_LOITER` 和 `TRIPPED_LAND`；
- 所有用例最终都在初始位置水平 100 m 内落地并上锁。

证据写入 `output/fault_campaigns/<UTC>_<PID>/`，包括每个团队 launch 日志和
原子更新的 `campaign_report.json`。

## 异常处置

若报告包含 `team_stack_intentionally_left_running`：

1. 不要执行 `deploy_zhihang.sh stop`，也不要结束 watchdog；
2. 观察 `/standard_vtol_0/mavros/state`、`extended_state` 和
   `/team/single_uav/watchdog/status`；
3. perception 用例中任务节点仍存活时，可调用 `/team/single_uav/return_home`；
4. 只有确认 `armed=false` 且 `landed_state=1` 后，才可停止团队 launch 和仿真。

纯策略和静态测试：

```bash
python3 -m unittest discover -v tools/fault_injection/test
```
