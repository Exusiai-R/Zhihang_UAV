# Windows CUDA inference server

1. Install the current NVIDIA driver and 64-bit Python 3.11.
2. Put `yolo26s_realview_v2_epoch60.onnx` in `model/`.
3. Run `setup_windows.ps1` once in PowerShell.
4. Run `start_server.bat` for each competition session.
5. Allow inbound TCP 8765 only on the private VM/host network.

The server refuses to start unless ONNX Runtime actually activates
`CUDAExecutionProvider`. It exposes `GET /v1/health` and `POST /v1/infer`, never
receives Gazebo truth, and serializes the three UAV requests through one model
session to avoid GPU-memory races.
