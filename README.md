# Zhihang independent team workspace

This workspace is intentionally separate from:

```text
/home/exusiai/PX4_Firmware
/home/exusiai/XTDrone
/home/exusiai/zhihang_ws
/home/exusiai/catkin_ws
```

Current team packages:

```text
src/zhihang_single_uav
src/zhihang_perception_dataset
src/zhihang_perception_msgs
src/zhihang_perception_runtime
src/zhihang_target_fusion
```

The checked-in configuration is shadow-only and has no official scoring or
Gazebo truth dependency. See the package README before any live test.

Next-stage execution documents:

- [Upper-host training workplan](docs/UPPER_HOST_TRAINING_WORKPLAN.md)
- [Lower-host development plan](docs/LOWER_HOST_NEXT_DEVELOPMENT_PLAN.md)
- [Lower-host implementation status](docs/LOWER_HOST_IMPLEMENTATION_STATUS.md)
