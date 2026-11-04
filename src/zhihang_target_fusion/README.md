# zhihang_target_fusion

单机/三机目标时间同步、世界坐标定位、静态聚类和动态 EKF 基线。生产节点不订阅仿真目标真值，也不发布官方评分消息。

## 坐标与时间

相机检测保留原图 ROS 时间戳。节点缓存 MAVROS `local_position/pose`，使用平移线性插值和四元数 SLERP；左右位姿最大间隔默认 100 ms，必要时最多等待 50 ms 获取右侧位姿。

MAVROS `local_position` 的原点不是比赛世界原点。启动时必须保持车辆上锁、落地，节点使用：

```text
官方 launch 中各机世界出生位姿
uav0=(2.3, 8.0, 0.0)、uav1=(2.3, 0.0, 0.0)、uav2=(2.3, -8.0, 0.0)
+ 启动时自机 local_position 的 20 个静止样本
-> 固定 world_from_local 刚体变换
```

该过程只使用官方 launch 参数和自机估计位姿，不读取车辆或目标 Gazebo 真值。现场静止验证得到世界 XY `(2.304, 8.003)`，与出生点平面差约 5 mm。正式定位输出 `frame_id=map`。

相机内参来自 `CameraInfo`；外参来自官方只读 SDF：

```text
xyz: [0.0, 0.0, -0.03]
rpy: [0.0, 1.5707963, 0.0]
```

检测中心射线与 `z=0` 平面求交。当前仍是平地基线，尚未处理地形高度。

## 批处理与融合

每个 `Detection2DArray` 恰好对应一个 `WorldObservationArray`，包括空帧。只有 `sync_valid=true` 的批次才能进入融合：

- class 0–5：同类距离门控、逐帧一对一关联、信息矩阵加权、至少 3 帧确认；
- class 6–7：世界 XY 常速度 EKF、马氏门控、至少 3 次独立证据确认、默认最多 3 s coasting；
- 静态与动态类别严格隔离；
- 每源相同或回退时间戳拒绝；跨源批次由 event-time heap 排序，以最慢源为 watermark，最长等待 1.5 s；
- 同一时间戳的多机独立证据合并处理，同一相机的一帧仍保持一对一关联；
- 动态轨迹根据 ROS 时间差而非空批次数退航，三路空批不会令轨迹以三倍速度删除；
- 输出 `/team/fusion/static_targets` 和 `/team/fusion/dynamic_tracks`，均为内部 `TargetTrackArray`。

三机入口：

```bash
roslaunch zhihang_target_fusion localizer_three_uav.launch
roslaunch zhihang_target_fusion fusion_three_uav.launch
```

除全局 `ready/status` 外，融合还发布 `/team/fusion/uavN/ready` 和 `/team/fusion/uavN/status`。全局 ready 要求三路近期均有成功处理的同步批次。

## 当前限制

- 三机接口和离线算法测试已经实现，仍需 GUI 仿真三路实时压力和飞行验证；
- 静止仿真视角没有目标，真实飞行检测/定位误差仍需 P2 航线量化；
- 定位协方差为保守基线，尚未完整传播姿态、时间和地形误差；
- 本包不接官方评分消息，也不承担 fleet 控制；只通过团队内部话题向上层提供目标轨迹。
