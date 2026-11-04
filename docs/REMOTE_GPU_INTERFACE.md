# 上位机 GPU 识别接口

本接口让 Windows 上位机只负责图像检测。飞控、位姿同步、坐标定位、
目标融合和官方结果发布仍全部留在 Ubuntu 虚拟机。接口不读取或传输
Gazebo 真值。

## 安全状态

- `remote_runtime_three_uav.launch` 默认 `enabled:=false`。
- 默认加载 `remote_three_uav_shadow.yaml`，结果发布到
  `/team/perception_remote/...`，不会覆盖当前本地识别结果。
- 只有完成影子测试后，才可显式加载 `remote_three_uav_active.yaml`。
- 激活远程正式话题前必须先停止本地 `central_perception_runtime`，两套节点
  不允许同时向 `/team/perception/uav*/detections` 发布。

## HTTP 协议

协议版本固定为 `1`。上位机监听例如 `http://192.168.137.1:8765`。

### 健康检查

虚拟机请求：

```text
GET /v1/health
Accept: application/json
X-Zhihang-Protocol: 1
```

上位机必须返回 HTTP 200：

```json
{
  "protocol_version": 1,
  "ready": true,
  "provider": "CUDAExecutionProvider",
  "model_name": "yolo26n_best_fp32_960.onnx",
  "model_sha256": "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b",
  "class_names": [
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red"
  ],
  "input_shape": [1, 3, 960, 960],
  "output_shape": [1, 300, 6]
}
```

### 推理请求

虚拟机请求：

```text
POST /v1/infer
Content-Type: image/jpeg
X-Zhihang-Protocol: 1
X-Zhihang-Request-Id: <32位请求ID>
X-Zhihang-Uav-Id: uav0
X-Zhihang-Stamp-Ns: <原始ROS图像时间戳，纳秒整数>
X-Zhihang-Image-Width: 1280
X-Zhihang-Image-Height: 720
X-Zhihang-Expected-Model-Sha256: <固定模型哈希>

<请求正文直接为JPEG字节，不是Base64>
```

上位机返回 HTTP 200。请求标识、无人机编号、时间戳和尺寸必须原样返回：

```json
{
  "protocol_version": 1,
  "request_id": "<原请求ID>",
  "uav_id": "uav0",
  "stamp_ns": 123456789000,
  "image_width": 1280,
  "image_height": 720,
  "model_name": "yolo26n_best_fp32_960.onnx",
  "model_sha256": "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b",
  "class_names": [
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red"
  ],
  "input_shape": [1, 3, 960, 960],
  "output_shape": [1, 300, 6],
  "preprocess_ms": 2.0,
  "inference_ms": 15.0,
  "postprocess_ms": 1.0,
  "detections": [
    {
      "class_id": 7,
      "class_name": "person_red",
      "confidence": 0.83,
      "x1": 512.0,
      "y1": 286.0,
      "x2": 548.0,
      "y2": 352.0
    }
  ]
}
```

空检测必须返回 `"detections": []`。所有框使用原始 1280×720 图像坐标，
不能返回 960×960 letterbox 坐标。

下位机默认使用 JPEG 质量90。实测质量80会使示例中的低置信度小人员目标消失，
质量90只增加约5.5 KiB和约3 ms往返时间，但恢复了该检测，因此不使用质量80。

## 下位机影子测试

先在普通虚拟机终端完成独立接口验收（Codex隔离终端不能访问局域网）：

```bash
cd /home/exusiai/Desktop/zhihang_team_ws
./scripts/check_upper_host_interface.sh http://<Windows_IP>:8765
```

只有输出 `"passed": true` 后，再启动ROS影子测试。

```bash
cd /home/exusiai/Desktop/zhihang_team_ws
source /opt/ros/noetic/setup.bash
source devel/setup.bash

export ZH_REMOTE_INFERENCE_URL=http://<Windows_IP>:8765
roslaunch zhihang_perception_runtime remote_runtime_three_uav.launch enabled:=true
```

检查：

```bash
rostopic echo -n 1 /team/perception_remote/status
rostopic hz /team/perception_remote/uav0/detections
rostopic echo -n 1 /team/perception_remote/uav0/detections
```

正式切换必须显式指定配置，并确保本地识别节点已停止：

```bash
roslaunch zhihang_perception_runtime remote_runtime_three_uav.launch \
  enabled:=true \
  runtime_config:=$(rospack find zhihang_perception_runtime)/config/remote_three_uav_active.yaml
```

## 下位机拒绝条件

以下任一情况都不会发布检测结果：

- 上位机未就绪或请求超时；
- 模型名称、SHA256、输入输出形状或八类顺序不一致；
- 请求ID、无人机编号、图像时间戳或图像尺寸没有原样返回；
- 检测框为空、越界，类别ID与名称不一致；
- 结果返回时图像已经超过 `max_result_age_sec`；
- 图像时间戳重复、倒退或明显超前于ROS仿真时间。
