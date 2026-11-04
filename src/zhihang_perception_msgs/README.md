# zhihang_perception_msgs

团队正式感知链路使用的内部 ROS 消息包，定义二维检测、世界坐标观测和动态目标轨迹的数据契约。

## 消息

- `Detection2D`：单个二维检测框和八分类结果。
- `Detection2DArray`：一帧图像的检测结果、模型身份和各阶段耗时。
- `WorldObservation`：与原始图像时刻对齐的 ENU 世界坐标观测。
- `WorldObservationArray`：一帧的完整定位批次；允许空数组，并显式标记时间同步是否有效。
- `TargetTrack`：融合后的目标身份、位置、速度和轨迹生命周期。
- `TargetTrackArray`：带世界坐标 Header 的静态/动态轨迹快照。

`Detection2DArray.header`、`WorldObservation.header` 和两个批消息必须保留原始图像的 `header.stamp`，不得改成推理或定位完成时刻。世界坐标消息的 `frame_id` 为 `map`。`covariance_xy` 固定按行主序编码 `[xx, xy, yx, yy]`。

`TargetTrack.state` 常量：

```text
0 STATE_TENTATIVE
1 STATE_CONFIRMED
2 STATE_COASTING
```

类别语义固定为：

```text
0..5  static:  prius_hybrid, car_lexus, car_opel, person_white,
               prius_hybrid_camo, fire_truck
6..7  dynamic: suv_camo, person_red
```

本包只包含团队内部消息，不发布官方评分话题，也不得依赖离线数据采集包。

## 构建与检查

在团队工作空间中构建：

```bash
cd /home/exusiai/Desktop/zhihang_team_ws
catkin build zhihang_perception_msgs --no-status
source devel/setup.bash
rosmsg show zhihang_perception_msgs/Detection2DArray
rosmsg show zhihang_perception_msgs/WorldObservation
rosmsg show zhihang_perception_msgs/WorldObservationArray
rosmsg show zhihang_perception_msgs/TargetTrack
rosmsg show zhihang_perception_msgs/TargetTrackArray
```

依赖该包的节点应在各自的 `package.xml` 和 `CMakeLists.txt` 中声明 `zhihang_perception_msgs`。
