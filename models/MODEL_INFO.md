模型文件位于 upper_host_cuda/model/yolo26s_realview_v2_epoch60.onnx（与上位机启动脚本的默认路径一致）。

# 本轮模型

- 文件：`yolo26s_realview_v2_epoch60.onnx`
- SHA256：`d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9`
- 默认推理端：Windows 5070 Ti，ONNX Runtime CUDA
- 赛方本地GPU路线：Ubuntu + ONNX Runtime `CUDAExecutionProvider`
- CPU保底路线：ONNX Runtime `CPUExecutionProvider`
- 输入尺寸：960 px
- 飞行图像默认置信度阈值：0.25

模型只返回图像检测框，不读取 Gazebo 真值、目标位姿或官方评分话题。
CUDA路线为强校验模式：请求CUDA但运行时没有实际启用CUDA时，启动立即失败。
