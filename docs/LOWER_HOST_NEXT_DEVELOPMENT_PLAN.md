# 下位机下一步开发计划

文档状态：执行版  
基线日期：2026-07-18  
适用环境：Ubuntu 20.04、ROS Noetic、Gazebo 11、PX4/XTDrone、VMware 虚拟机

> 2026-07-19 实施进度：Phase 0–4 基线和 Phase 2 单机全负载资格飞行已完成；Phase 6 已完成无控制三机影子监控、覆盖规划和故障重分配纯逻辑。官方评分适配、三机中心推理和三机授权实飞仍未开放。实测结果与启动方法见 [LOWER_HOST_IMPLEMENTATION_STATUS.md](LOWER_HOST_IMPLEMENTATION_STATUS.md)。

## 1. 阶段结论

当前单机飞控已经在完整感知负载下完成固定航线、返航、降落和上锁；训练模型已经进入 ROS 数据流。下一阶段的关键路径是：

```text
单机实时 2D 检测
-> 图像/位姿时间同步
-> 世界坐标定位
-> 静态融合与动态跟踪
-> 内部终局结果
-> 官方评分适配
-> 三机协同覆盖
```

三机只允许继续开发影子控制面和离线算法；在“单机合法世界坐标结果 + 评分 shadow”稳定前，不创建三机正式控制 launch，也不向官方评分话题发布任何测试消息。

## 2. 当前基线

### 2.1 现有包

```text
src/zhihang_single_uav          单机飞控与安全状态机
src/zhihang_perception_dataset 离线数据采集工具，禁止成为正式感知依赖
src/zhihang_perception_runtime 实时 ONNX 检测
src/zhihang_target_fusion      世界定位、静态融合和动态跟踪
src/zhihang_fleet_manager      覆盖规划与三机影子任务监督
```

最新测试结果：179 tests，0 errors，0 failures。正式感知代码不能写入离线数据包，也不能把耗时推理塞进 `single_uav_mission_node.py`。

### 2.2 下位机资源

```text
CPU：8 个 VMware vCPU
内存：7.7 GiB
系统盘剩余：约 3.9 GiB
GPU：无可用 CUDA GPU
```

现有隔离环境：

```text
/home/exusiai/zhihang_envs/dataset_py38
Python 3.8
rospy
cv_bridge
OpenCV 4.2
NumPy 1.24
ONNX Runtime 1.16.3
```

不得在本机安装 PyTorch/Ultralytics 作为正式运行依赖。

### 2.3 默认模型

```text
train_result/models/yolo26n_best_fp32_960.onnx
SHA256: 82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b
```

本机纯前向参考：

| ORT线程 | n 中位延迟 | 参考FPS |
|---:|---:|---:|
| 1 | 约187 ms | 5.4 |
| 2 | 约112 ms | 8.9 |
| 4 | 约60–65 ms | 15–16 |
| 6 | 约56 ms | 17–18 |

正式仿真还要与 Gazebo、PX4 和 GUI 竞争 CPU，初始配置使用 4 个 ORT 线程、推理限频 5 Hz；若飞控或仿真抖动，降为 2 线程或 3 Hz。

## 3. 不可违反的目标语义

```text
static：class_id 0–5
  prius_hybrid
  car_lexus
  car_opel
  person_white
  prius_hybrid_camo
  fire_truck

dynamic：class_id 6–7
  suv_camo
  person_red
```

`suv` 是移动干扰项，不得当成 `suv_camo`。现有 `labels_coarse2` 对 `suv_camo` 的映射错误，正式运行只能依据上述八分类 ID 映射。

科目一静目标发布时 `model_name=static_target`；科目二内部态势和动态终局消息保留真实模型名。

## 4. 推荐新增包

```text
src/
├── zhihang_perception_msgs/
│   └── 团队内部检测、世界观测和轨迹消息
├── zhihang_perception_runtime/
│   └── 图像接入、原生ORT推理和诊断
├── zhihang_target_fusion/
│   └── 时间同步、定位、静态聚类和动态跟踪
├── zhihang_score_adapter/
│   └── 官方消息组装与一次性发布
└── zhihang_fleet_manager/
    └── 三机任务分配、覆盖和故障重分配
```

第一阶段只创建前三个包。评分适配和 fleet manager 必须在前置验收通过后再启用。

## 5. 团队内部消息

### 5.1 Detection2D.msg

```text
uint8 class_id
string class_name
float32 confidence
float32 x1
float32 y1
float32 x2
float32 y2
```

### 5.2 Detection2DArray.msg

```text
std_msgs/Header header
uint32 image_width
uint32 image_height
string uav_id
string model_name
string model_sha256
float32 preprocess_ms
float32 inference_ms
float32 postprocess_ms
float32 frame_age_ms
Detection2D[] detections
```

### 5.3 WorldObservation.msg

```text
std_msgs/Header header
string uav_id
uint8 class_id
string class_name
float32 confidence
geometry_msgs/Point position_enu
float32[4] covariance_xy
float32 localization_age_ms
```

### 5.4 TargetTrack.msg

```text
uint32 track_id
uint8 class_id
string class_name
float32 confidence
geometry_msgs/Point position_enu
geometry_msgs/Vector3 velocity_enu
uint64 first_seen_ns
uint64 last_seen_ns
uint32 hit_count
uint32 miss_count
uint8 state
```

所有消息必须保留原始图像 `header.stamp`，不得用推理完成时间覆盖检测时间。

## 6. ROS 接口

### 6.1 单机输入

| 话题 | 类型 |
|---|---|
| `/standard_vtol_0/camera/image_raw` | `sensor_msgs/Image` |
| `/standard_vtol_0/camera/camera_info` | `sensor_msgs/CameraInfo` |
| `/standard_vtol_0/mavros/local_position/pose` | `geometry_msgs/PoseStamped` |
| `/standard_vtol_0/mavros/state` | `mavros_msgs/State` |
| `/clock` | `rosgraph_msgs/Clock` |

### 6.2 团队输出

| 话题 | 用途 |
|---|---|
| `/team/perception/uav0/detections` | 2D 检测 |
| `/team/perception/uav0/ready` | 模型和相机健康状态 |
| `/team/perception/uav0/status` | 1 Hz 诊断 JSON |
| `/team/localization/uav0/observations` | 世界坐标观测 |
| `/team/fusion/static_targets` | 静态融合结果 |
| `/team/fusion/dynamic_tracks` | 动态轨迹 |
| `/team/situation/final_result` | 终局候选，非官方消息 |

调试图话题默认关闭；开启时必须限频，禁止默认保存全量视频填满系统盘。

## 7. Phase 0：规则和交付物冻结

工期：0.5–1 天。

任务：

1. 将模型 SHA、类别顺序、输入输出形状写入只读配置；
2. 启动时计算模型 SHA，不匹配立即退出；
3. 修正团队代码中的静态/动态映射；
4. 为 `suv_camo -> dynamic` 增加回归测试；
5. 保持 `train_result` 原样，运行时不把缓存写入交付目录；
6. 建立 production boundary 测试，扫描正式源码不得包含：

   ```text
   /gazebo/model_states
   /zhihang2026/static_targets/pose
   /zhihang2026/dynamic_targets/pose
   GENERATE_DATASET_ONLY
   ```

评分适配器包是唯一允许包含两个官方发布话题的团队包。

验收：类别和模型契约单测全部通过，错误模型、错误类别、错误输出形状均拒绝启动。

## 8. Phase 1：原生 ONNX Runtime 检测节点

工期：2–3 天。

### 8.1 数据流

```text
sensor_msgs/Image
-> CvBridge BGR
-> centered letterbox 960×960，padding=114
-> BGR to RGB
-> NCHW FP32 / 255
-> ONNX Runtime
-> confidence filter
-> 去 padding、除 gain、裁剪到原图
-> Detection2DArray
```

1280×720 图像的基线参数：

```text
gain=0.75
left=0
top=210
```

交付 ONNX 已输出 `[x1,y1,x2,y2,confidence,class_id]`。首版只做置信度过滤；若增加 class-wise NMS，必须在 calibration 数据上验证，不能用 test 调参。

### 8.2 调度

- 图像订阅 `queue_size=1`；
- 回调只保存最新消息，不执行推理；
- 独立工作线程按最大 5 Hz 取最新帧；
- 推理过程中到达的新帧覆盖旧等待帧；
- 超龄帧直接丢弃；
- 节点退出必须正确 join 工作线程和释放 ORT session；
- `ready=true` 需要同时满足模型、相机、CameraInfo 和工作线程健康。

### 8.3 诊断字段

```text
input_fps
output_fps
preprocess_ms
inference_ms
postprocess_ms
frame_age_ms
dropped_stale_frames
overwritten_frames
queue_depth
rss_mib
model_sha256
last_error
```

### 8.4 验收

1. 使用干净原图进行合成 ROS 输入，框坐标误差小于 1 px；
2. 相机断流 1 秒内 `ready=false`；
3. 模型路径错误不能假装 ready；
4. Gazebo GUI 静止运行 10 分钟：

   ```text
   output_fps >= 3 Hz
   P95 frame_age <= 500 ms
   队列深度始终 <= 1
   RSS 增长 <= 50 MiB
   无持续积压
   ```

5. 感知节点被杀死不影响飞控状态机。

## 9. Phase 2：单机固定航线 shadow 感知

状态：2026-07-19 已通过全负载资格飞行。

运行现有单机任务，感知节点只观察，不参与控制：

```text
官方仿真/通信/位姿/目标运动
-> score bag 开始记录
-> 单机飞控
-> 感知 runtime
-> 内部检测日志
```

团队开发 bag 需额外记录相机、CameraInfo、MAVROS pose、内部检测和诊断；官方 `score1.bag` 的规定话题和启动顺序不得改变。

验收：

- 飞控 setpoint 频率稳定；
- 感知开启前后仿真实时因子和状态机超时无明显恶化；
- 任务以 `COMPLETE + armed=false + ON_GROUND` 结束；
- 感知崩溃、相机断流、推理超时均不阻断返航降落；
- 一键清理后无残留推理线程、ROS 节点和 worker。

实测交付：`output/flight_qualification/20260719T072934Z_uav0_92499`，5/5 航点、`COMPLETE`、`armed=false`、`ON_GROUND`，控制循环 P95 67.38 ms，感知健康全程 READY。

## 10. Phase 3：时间同步与世界坐标定位

工期：2–3 天。

### 10.1 位姿同步

- 保存最近 5–10 秒 `PoseStamped` 环形缓冲；
- 以图像 `header.stamp` 查找前后位姿；
- 平移线性插值；
- 姿态四元数 SLERP；
- 超出缓存或时间差过大则拒绝定位；
- 使用 ROS 仿真时间，不混用 wall time。

### 10.2 内外参

内参从每架无人机对应 `CameraInfo.K` 读取并现场核对。

官方 SDF 当前显示相机挂载：

```text
position: 0 0 -0.03
rpy:      0 1.5707963 0
```

必须只读核对实际启动模型、frame_id 和轴向。没有正式 camera TF 时，由团队配置保存经验证的固定外参；禁止从 `/gazebo/model_states` 获取生产位姿。

### 10.3 定位算法

1. 取检测框中心像素；
2. `K^-1 [u,v,1]` 得到相机射线；
3. 相机外参转机体系；
4. 图像时间对应的无人机姿态转 ENU；
5. 与地面平面求交；
6. 根据像素、姿态和时间误差传播二维协方差；
7. 输出 `WorldObservation`。

开发阶段允许离线读取真值评价误差，但真值读取只能存在于 `tools/offline_eval/`，正式节点和 launch 禁止订阅真值。

验收门槛：

| 阶段 | Median XY | P90 XY |
|---|---:|---:|
| 基线 | <= 3 m | <= 8 m |
| 冲分目标 | <= 2 m | <= 5 m |

同时要求位姿匹配时间差 P95 小于 50 ms，无法同步的观测不得进入融合。

## 11. Phase 4：静态融合与动态跟踪

工期：3 天。

### 11.1 静态目标

仅接收 class 0–5：

- 单轨/单机至少 3 帧确认；
- 同类空间门限聚类；
- 置信度与定位协方差加权；
- 多视角观测降低协方差；
- 同一目标重复簇合并；
- 长时间只有单帧的低置信候选丢弃；
- `person_white`、`fire_truck` 和遮挡目标进入主动复查队列。

内部保留模型名，科目一终局转换为 `static_target`。

### 11.2 动态目标

仅接收 class 6–7：

- `suv_camo` 与 `person_red` 分类别关联；
- 世界坐标常速度 EKF；
- 马氏距离门控；
- 3 帧命中后确认；
- 允许 2–3 帧短暂漏检；
- 保存起点、终点、起止时间戳和完整平滑轨迹；
- `person_red` 召回不足时使用低阈值候选 + 轨迹确认，不能把低阈值单帧直接输出。

### 11.3 验收

```text
静目标重复率 <= 5%
静目标错误合并率 <= 2%
确认轨迹 ID switch <= 5%
短时漏检不产生新轨迹
轨迹起止时间戳单调
动态输出同时覆盖 suv_camo 与 person_red
```

## 12. Phase 5：官方评分适配器

工期：1–2 天。

官方消息：

```text
Category:
  uint64 timestamp
  string model_name
  float32 x
  float32 y

CategoryInfo:
  uint64 header_timestamp
  Category[20] categories
```

官方话题：

```text
/zhihang2026/static_targets/pose
/zhihang2026/dynamic_targets/pose
```

两个话题都以第一次收到的消息评分。因此评分适配器必须：

- 独立包、独立进程；
- 默认 `enable_official_publish=false`；
- shadow 模式只发布团队内部镜像；
- 不在启动时发布空消息；
- 不在检测过程中增量发布；
- 仅在终局结果冻结、容量和字段验证通过后各发布一次；
- 发布后写入不可逆 latch，拒绝第二次发送；
- header 和 detection timestamp 使用 ROS 仿真纳秒；
- 发布前验证有限数值、边界、重复和最多 20 条；
- 固定数组未使用槽位的编码方式必须通过独立假评分器和官方消息实例验证。

当前 `/home/exusiai/zhihang_ws/devel/setup.bash` 含失效的 `/home/cjm` 硬编码链接。不得修改官方目录。短期可由团队 wrapper 只读注入：

```text
/home/exusiai/zhihang_ws/devel/.private/custom_msgs/lib/python3/dist-packages
```

或在团队构建空间从官方只读 msg 源重新生成消息。无论采用哪种方案，必须验证 `CategoryInfo` MD5：

```text
d3deaefd0db242a638a293c3b259859d
```

## 13. Phase 6：三机协同覆盖

前置门槛：单机检测、定位、融合、评分 shadow 全部通过。

工期：4–5 天。

### 13.1 飞控实例化

以下接口已完成参数化，并已用三机无控制影子 launch 验证命名空间隔离：

```text
uav_id
vehicle_ns
command_ns
team_ns
start_service
return_service
mission_state_topic
status_topic
```

三架无人机分别拥有状态机和 watchdog，fleet manager 只分配任务，不绕过单机安全门。

当前安全入口：

```bash
roslaunch zhihang_fleet_manager three_uav_coordination_shadow.launch
```

默认 `MONITOR_ONLY`，`actionable=false`，不发布控制或评分消息。搜索边界尚未现场确认，因此 checked-in 配置故意不包含任何边界坐标。

### 13.2 中心推理调度

不要启动三个 960 ONNX session。采用：

```text
uav0 latest frame ┐
uav1 latest frame ├-> 单一 ORT session，公平轮询/优先级调度
uav2 latest frame ┘
```

目标：总推理 8–12 Hz，每机 2–4 Hz；对低置信复查无人机临时提高优先级，但不得让其他无人机长期饥饿。

### 13.3 覆盖策略

- 根据现场确认的搜索边界划分三个连通区域；
- 每区往复式航线，视场重叠 15%–25%；
- 航线端点留转弯余量；
- 设置横向/高度安全间距；
- 覆盖栅格记录已观测、低质量、需复查区域；
- 无人机故障后将未覆盖栅格重新分配；
- 弱目标候选触发局部降高或换角度复查；
- 所有无人机最终回到原点半径 100 m 起降区域并上锁。

已完成的算法基线：矩形边界必须显式 `verified=true` 且带审计引用；三等分无缝条带；往复式航线；最大 50 m 线段重采样；唯一任务 ID；状态陈旧检测；3 秒故障宽限；最小负载重分配；恢复机不抢占；每任务重分配次数上限。尚未确认的比赛边界不会被虚构或写入默认配置。

### 13.4 验收

```text
三机均完成解锁、起飞、任务、返航、降落、上锁
无碰撞、无控制话题竞争
离线真值评估的目标覆盖率 = 100%
每个覆盖栅格只由明确责任机执行或有冲突仲裁
单机失效后剩余任务能够重分配
最后一机在 35 min 门限内上锁
```

## 14. Phase 7：态势图

工期：2 天，可与三机后半段并行。

输出两张图：

1. 全态势图：静目标模型名、位置、时间戳，动态轨迹、起终点；
2. 动目标专用图：仅动态目标，突出时序和身份一致性。

必须包含：

- 与仿真 ENU 一致的原点和 XY 方向；
- 坐标轴、等比例尺度和比例尺；
- 图例、模型名称、时间戳；
- 静态与动态不同符号；
- 轨迹起点、终点和方向；
- 标签避让，禁止文字大面积重叠；
- PNG 和生成所需 JSON/CSV 同时保存。

## 15. 测试矩阵

| 层级 | 测试内容 | 必须通过 |
|---|---|---|
| 单元 | letterbox、逆映射、SHA、类别、时间缓存、射线求交 | 是 |
| 合成ROS | 干净图片、时间戳、断流、错误模型 | 是 |
| 静止仿真 | 10分钟性能、内存、队列 | 是 |
| 单机飞行 | 感知shadow、返航降落、故障隔离 | 是 |
| 定位 | 多高度、多姿态、误差分位数 | 是 |
| 融合 | 重复、遮挡、漏检、轨迹交叉 | 是 |
| 评分shadow | 固定数组、空槽、一次性门控 | 是 |
| 三机 | 覆盖、冲突、故障重分配 | 是 |
| 长稳 | 完整比赛时长、资源、日志 | 是 |

故障注入至少覆盖：

- 杀死感知节点；
- 模型文件损坏或路径错误；
- 相机断流；
- 图像时间戳冻结/回退；
- 位姿延迟或缺失；
- 推理超时；
- 单架无人机通信丢失；
- 评分适配器重复触发；
- 一键清理后旧 worker 残留。

## 16. 推荐排期与关键路径

| 天 | 下位机主线 | 上位机并行依赖 |
|---:|---|---|
| D1 | 规则修正、消息包、模型契约 | 补 v1 可复现材料 |
| D2–D3 | ORT runtime、ROS检测、单测 | 数据审计与 person_v1 |
| D4 | GUI 10分钟性能调优 | P1/P2 训练 |
| D5 | 单机固定航线 shadow | flight 数据补强 |
| D6–D7 | 位姿缓存、外参、地面求交 | 人员/八分类 v2 训练 |
| D8–D9 | 静态聚类、动态 EKF | 冻结 test、ONNX 导出 |
| D10 | score adapter shadow | handoff_v2 |
| D11–D14 | 三机参数化、中心推理和覆盖 | 新模型可选接入 |
| D15 | 完整仿真、故障注入和终局发布演练 | 结果复核 |

关键路径不因上位机新模型延期而停止：下位机先用现有 n ONNX 完成接口和算法闭环，新模型必须保持同一契约或通过适配层接入。

## 17. 每阶段完成定义

进入下一阶段前必须满足：

1. 本阶段全部自动测试通过；
2. 生成版本化日志和量化报告；
3. 不存在官方文件修改；
4. production boundary 扫描通过；
5. 没有残留进程和控制话题竞争；
6. 能回滚到上一稳定配置；
7. 新功能默认 shadow，不会意外发布官方结果；
8. 飞控安全状态机测试持续为零失败。

## 18. 下一次实施的五个任务

1. 创建 `zhihang_perception_msgs` 和 `zhihang_perception_runtime`；
2. 实现原生 ORT、960 letterbox、最新帧队列和诊断；
3. 完成干净原图合成 ROS 测试及 10 分钟 GUI 基准；
4. 创建位姿缓存与相机外参配置，打通世界坐标观测；
5. 实现静态 0–5 聚类和动态 6–7 跟踪的最小基线。

在以上五项完成前，不创建三机正式评分发布流程。
