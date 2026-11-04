# zhihang_perception_runtime

上位机 GPU 远程识别接口见
[`docs/REMOTE_GPU_INTERFACE.md`](../../docs/REMOTE_GPU_INTERFACE.md)。远程 launch
默认关闭，并默认使用独立影子话题，不会替换本地 ONNX 节点。

CPU-only ROS 感知包。单机入口保持兼容；三机入口由一个 ONNX Runtime session 和一个 worker 公平服务三路相机，不依赖 PyTorch、Ultralytics、离线数据包或仿真目标真值。

## 固定模型契约

```text
model: train_result/models/yolo26n_best_fp32_960.onnx
sha256: 82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b
input:  [1, 3, 960, 960] FP32 RGB
output: [1, 300, 6] FP32 [x1,y1,x2,y2,confidence,class_id]
```

启动时会同时核对文件名、SHA、输入输出形状/类型和八类别元数据，任何不一致都会拒绝启动。

## 调度与接口

- 输入：`/standard_vtol_0/camera/image_raw`、`camera_info`；
- 输出：`/team/perception/uav0/detections`、`ready`、`status`；
- 图像回调只写入单槽 latest-frame buffer；
- 独立 worker 最多 5 Hz，4 个 ORT intra-op 线程；
- 过期、未来、零时间戳和回退时间戳 fail-closed；
- `ready=true` 同时要求模型、CameraInfo、相机输入、worker 和近期推理输出健康；
- 节点退出使用 Event、关闭队列和有界 join；
- 默认不发布调试图，不写图片或视频。

三机入口 `runtime_three_uav.launch` 使用三个独立 latest-only 槽、总计最多 5 Hz 的单 worker 和 0.75 s 饥饿上限，输出：

```text
/team/perception/uav{0,1,2}/detections
/team/perception/uav{0,1,2}/ready
/team/perception/uav{0,1,2}/status
/team/perception/ready
/team/perception/status
```

全局状态中的 `session_count` 固定为 1；每源状态分别报告输入/输出频率、服务等待、覆盖帧、队列深度、帧龄和时间戳错误。三槽总队列深度永远不超过 3。

只有开发录包可以打开推理帧：同时设置 `publish_debug_image:=true` 和 `debug_authorization:=RECORD_DEVELOPMENT_ONLY`。本地 ONNX 和远程 GPU 两种后端均输出 `/team/qualification/uavN/inference_image/compressed`，其 Header 与对应 `Detection2DArray` 完全相同；远程后端保存的字节就是送往上位机的完整 JPEG。该功能默认关闭且令牌错误时拒绝启动。

## 启动

不要直接依赖 `.bashrc` 或 venv activation。统一使用：

```bash
cd /home/exusiai/Desktop
./deploy_zhihang.sh start
./deploy_zhihang.sh team-shadow
```

`team-shadow` 会显式使用：

```text
/home/exusiai/zhihang_envs/dataset_py38/bin/python3
```

并依次检查模型、相机、位姿、推理、定位同步和融合状态。感知退出不会关闭飞控，且该 launch 不包含控制或官方评分发布者。

## 10 分钟基准

```bash
source /opt/ros/noetic/setup.bash
source /home/exusiai/Desktop/zhihang_team_ws/devel/setup.bash
rosrun zhihang_perception_runtime benchmark_shadow.py \
  --duration 600 \
  --output /home/exusiai/Desktop/zhihang_team_ws/output/benchmarks/runtime_gui_uav0.json
```

验收使用墙钟而非 ROS 仿真时间计算 FPS，避免实时因子变化使 `rostopic hz` 产生误导。

三机感知单独启动命令：

```bash
roslaunch zhihang_perception_runtime runtime_three_uav.launch
```
