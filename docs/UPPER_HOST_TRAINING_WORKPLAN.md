# 上位机训练细化工作文档

文档状态：执行版  
基线日期：2026-07-18  
适用环境：64 位 Windows、NVIDIA GeForce RTX 5070 Ti Laptop GPU  
工作空间：上位机同步得到的 `zhihang_team_ws`

## 1. 目标与边界

上位机负责数据审计、数据版本派生、GPU 训练、独立验证、ONNX 导出和训练证据交付，不承担 Windows 原生 ROS/PX4/Gazebo 联调。

本阶段需要同时解决两个问题：

1. 提升现有八分类模型在真实飞行图像上的泛化能力，重点补强 `person_white`、`person_red` 和 `fire_truck`。
2. 建立一套人员专项方案：先稳定检测“人”，再在轨迹级判断 `red/white/unknown`。

允许在上位机的团队工作空间副本和 `output/training_windows/` 中创建、修改和删除训练中间产物；不得修改原始数据集、官方 PX4/XTDrone/Gazebo/ROS 文件，也不得把冻结 test 回灌训练集。

## 2. 已冻结的基线

### 2.1 数据集

数据集：`output/datasets/zhihang_v1`

| 集合 | 图像数 | 说明 |
|---|---:|---|
| train | 9600 | controlled 与 flight run0/1 |
| val | 1200 | 包含独立 flight run2 |
| test | 1200 | 包含独立 flight run3，禁止调参 |

八类别顺序必须保持：

```text
0 prius_hybrid
1 car_lexus
2 car_opel
3 person_white
4 prius_hybrid_camo
5 fire_truck
6 suv_camo
7 person_red
```

### 2.2 规则纠错

根据官方手册第 4–5 页跨页表格和官方 `model_state.py`：

```text
静态目标：class_id 0–5
动态目标：class_id 6–7，即 suv_camo、person_red
动态干扰项：suv
```

当前团队数据工具中的：

```python
STATIC_CLASSES = frozenset(MODEL_CLASSES[:-1])
```

错误地把 `suv_camo` 归为静态目标。因此：

- `labels_model8` 不受影响，可继续用于八分类训练；
- 现有 `labels_coarse2` 不得用于正式训练或发布映射；
- 修正后只能生成新的版本化派生标签，禁止覆盖 `zhihang_v1`；
- 必须新增单元测试，明确 `suv_camo` 与 `person_red` 都映射为 `dynamic_target`。

### 2.3 已交付模型

默认部署候选：

```text
train_result/models/yolo26n_best_fp32_960.onnx
SHA256: 82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b
```

现有独立 test 汇总：

| 模型 | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| yolo26n PT | 91.79% | 84.05% | 88.44% | 63.66% |
| yolo26s PT | 94.29% | 85.68% | 90.12% | 65.18% |

下位机以原生 ONNX Runtime、`conf=0.25`、同类 IoU 0.5 做的固定工作点复核显示：

| 类别 | controlled Recall | flight Recall |
|---|---:|---:|
| prius_hybrid | 95.2% | 90.0% |
| car_lexus | 87.3% | 88.7% |
| car_opel | 94.1% | 85.0% |
| person_white | 87.3% | 67.9% |
| prius_hybrid_camo | 96.5% | 89.5% |
| fire_truck | 97.3% | 80.2% |
| suv_camo | 97.8% | 90.0% |
| person_red | 88.6% | 46.4% |

这组固定阈值指标不是 mAP 替代值，但清楚显示了 flight 域差距，尤其是红色人员。

### 2.4 训练环境锁定

首轮交付记录的上位机环境为：

```text
Windows build 26200，AMD64
GPU: NVIDIA GeForce RTX 5070 Ti Laptop GPU，12227 MiB
Driver: 596.13
nvidia-smi CUDA: 13.2
Python: 3.11.9
PyTorch: 2.13.0+cu130
torchvision: 0.28.0+cu130
Ultralytics: 8.4.92
ONNX: 1.15.0
ONNX Runtime: 1.27.0
OpenCV: 5.0.0
NumPy: 2.4.4
```

新实验应复用隔离环境或创建新的版本化环境，禁止在同一个正式 run 中途升级依赖。每次正式训练前保存：

```powershell
nvidia-smi | Out-File <run>\nvidia-smi-before.txt
python -m pip freeze | Out-File <run>\requirements-resolved.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

必须得到 `torch.cuda.is_available() == True`。不得把正式训练静默回退到 CPU，也不得为解决 Python 包问题擅自升级显卡驱动。

## 3. 首轮交付需要补齐的材料

在开始新训练前，先从上位机原训练目录补齐以下文件。补交不应覆盖当前 `train_result`，建议放到：

```text
output/training_windows/reproducibility_v1/
```

必须包含：

- n/s 正式训练的 `args.yaml`；
- n/s 的 `results.csv` 和完整训练日志；
- 完整训练、验证和导出命令；
- `pip freeze` 或解析后的锁定依赖；
- test 原始总体与逐类 JSON/CSV；
- PT/ONNX 全 test 对比 JSON；
- CPU benchmark 原始结果和测量脚本；
- 数据集版本、配置、模型和报告的 SHA256；
- 若确需断点续训，补充未经 strip 的 `last.pt`。

现有 `last.pt` 已被 strip，只能作为新训练初始化权重，不能恢复原优化器和 epoch。

## 4. 数据审计与版本派生

### 4.1 保持只读原始层

不得直接修改：

```text
output/datasets/zhihang_v1/raw/
output/datasets/zhihang_v1/images/
output/datasets/zhihang_v1/labels_model8/
output/datasets/zhihang_v1/metadata/
```

新数据版本建议：

```text
output/datasets/derived/
├── zhihang_v2_8class/
├── person_v1_detect/
├── person_v1_color/
└── audit_queues/
```

派生数据优先使用 NTFS hardlink 或只读引用，避免重复复制图像；标签、索引和报告独立生成。

### 4.2 语义标注复审

现有自动审计只证明文件完整和坐标合法，不能证明没有漏标。必须使用未绘制框的原始图，而不是 `train_result/examples/input` 中已经带真值文字的预览图。

自动建立以下审计队列：

1. 模型 `confidence >= 0.50` 且与任何同类 GT 的 IoU 小于 0.3；
2. GT 存在但模型未匹配的漏检帧；
3. `objects=[]` 但模型存在高置信输出的帧；
4. 框高 `<16 px`、`16–32 px` 的人员样本；
5. 遮挡率大于 50% 的样本；
6. 所有 `recovery_augmentation` 样本；
7. 所有官方干扰模型出现的帧。

至少人工复核：

- 每类 100 张；
- 每个 flight run 100 张；
- 200 张负样本；
- 所有高置信疑似漏标；
- `controlled_007827` 等已发现疑似未记录可见目标的样本。

审计输出不得直接改原标签，应生成：

```text
audit_queues/<version>/decisions.csv
audit_queues/<version>/approved_patch.jsonl
audit_queues/<version>/previews/
```

每条决定记录：样本 ID、原标签、建议标签、理由、审核人、时间和数据版本。

### 4.3 切分原则

- 冻结现有 test，不参与阈值和增强选择；
- flight 必须按 run/轨迹分组，禁止相邻帧跨集合；
- 新采 flight 数据单独保留一个从未调参的 holdout；
- 新建 calibration 集，只用于置信度、NMS、跟踪和颜色阈值；
- 对排除 recovery augmentation 的 test 子集单独报告敏感性结果；
- 同时检查 SHA256 和感知哈希近重复。

## 5. 数据补强重点

### 5.1 人员

需要补充：

- 8–30 m 高度下的远距离人员；
- 框高 `<16`、`16–32`、`32–64`、`>64 px` 四档；
- 运动模糊、侧倾、航向变化、背光、阴影、过曝；
- 树木和车辆遮挡、出画、多人相邻；
- 红白面积小、颜色不明确的 `unknown`；
- 红白车辆局部、消防车、路牌、建筑高光等硬负样本；
- 真实飞行视角的无人纯背景。

### 5.2 fire_truck

当前 flight 固定工作点 Precision 约 79.4%、Recall 约 80.2%。专项补充：

- 树冠遮挡；
- 高空小目标；
- 与 ambulance、bus、红白色块的混淆；
- 不同朝向和部分出画；
- 飞行运动模糊和低对比。

### 5.3 动态 suv_camo

`suv_camo` 是动态目标，不是静态目标。训练数据需覆盖：

- 行驶方向变化；
- 连续视频中的尺度变化；
- 与动态干扰项 `suv` 的外观区分；
- 轨迹交叉或接近静态车辆时的数据关联场景。

## 6. 训练实验矩阵

每个实验只改变一个主要变量，记录数据版本、配置、随机种子和 Git 提交号。

### 6.1 八分类主线

| 编号 | 实验 | 目的 |
|---|---|---|
| E0 | 冻结现有 n/s 重跑验证 | 建立可复现基线 |
| E1 | yolo26n + 纠错后的 v2 数据 | 检查语义审计收益 |
| E2 | E1 + flight 域补强 | 提升真实飞行 Recall |
| E3 | E2 + fire_truck 硬负样本 | 降低消防车误报和漏检 |
| E4 | yolo26s 同数据对照 | 判断精度收益是否值得延迟 |

默认训练参数起点：

```text
imgsz=960
epochs=150
patience=30
device=0
batch=-1
cache=False
seed=20260713
deterministic=True
save_period=10
```

先用 2 epoch 冒烟确认数据和 CUDA，再执行长训。Windows DataLoader 异常时依次尝试 `workers=4/2/0`。

命令模板：

```powershell
yolo detect train `
  model=yolo26n.pt `
  data=<绝对路径>/dataset.yaml `
  imgsz=960 epochs=150 patience=30 `
  batch=-1 device=0 workers=4 cache=False `
  seed=20260713 deterministic=True save_period=10 `
  project=<绝对路径>/output/training_windows/runs `
  name=E2_yolo26n_8class_flight_v2
```

### 6.2 人员检测主线

派生一类 person 标签：

```text
person_white + person_red -> person
```

原八分类标签不修改。

| 编号 | 实验 | 说明 |
|---|---|---|
| P0 | 现有 yolo26s，仅统计人员 | 冻结基线 |
| P1 | person-only yolo26n，960 | 低算力部署基线 |
| P2 | person-only yolo26s，960 | 精度对照 |
| P3 | P2 + flight/小目标/遮挡补强 | 主候选 |
| P4 | P3 + 2×2 SAHI，20%–25% overlap | 只在召回收益明显时保留 |
| P5 | RF-DETR-Small/Nano | 上位机精度研究支线，不默认部署 |

不要同时改变模型、分辨率、切分和增强。

### 6.3 红白颜色分类

检测框裁取人体上半身/躯干，建立：

```text
red
white
unknown_or_ambiguous
```

实验：

| 编号 | 模型 | 用途 |
|---|---|---|
| C1 | MobileNetV3-Small | 低算力主候选 |
| C2 | ResNet18 | 精度对照 |

增强允许亮度、曝光、阴影、白平衡、压缩、运动模糊和降采样；禁止会反转颜色语义的激进 hue 变换。最终颜色由 3–5 帧 EMA 或多数投票生成，低质量轨迹允许输出 `unknown`。

## 7. 评价指标与准入门槛

### 7.1 八分类

必须分别报告：

- controlled、flight 和新增 holdout；
- 总体及逐类 Precision、Recall、AP50、AP50-95；
- FP/negative-image；
- 按框高、遮挡率、飞行 run 和光照分桶的 Recall；
- 官方干扰模型上的 FP；
- PT 与 ONNX 全 test 差异。

进入下位机候选池的目标门槛：

```text
flight 总体 Precision >= 90%
flight 总体 Recall >= 90%
六个静态目标逐类 Recall >= 88%
person_white flight Recall >= 85%
fire_truck flight Recall >= 88%
PT -> ONNX mAP50-95 绝对下降 <= 0.002
```

### 7.2 人员与轨迹颜色

```text
person flight Recall >= 90%
背景 FP/image <= 0.05
轨迹级 red/white macro-F1 >= 95%
错误颜色轨迹率 <= 2%
首次轨迹确认 <= 1.0 s
```

上述指标必须在冻结 test 和新增真实飞行 holdout 上同时报告。若未达到，不得把“未检出人员”用于关键控制或最终态势完整性结论。

## 8. ONNX 导出与验证

主交付格式：FP32 静态 ONNX。

```powershell
yolo export `
  model=<run>/weights/best.pt `
  format=onnx imgsz=960 batch=1 `
  dynamic=False simplify=True device=0
```

必须确认：

- 输入为 `[1,3,960,960]` FP32；
- 类别顺序正确；
- 输出契约明确；
- `onnx.checker` full check 通过；
- CPUExecutionProvider 可创建会话；
- 完整 test 上 PT/ONNX 对比通过；
- 使用干净原图生成示例，禁止用已画真值框的预览图；
- 所有模型和报告生成 SHA256。

如导出 TensorRT FP16，只作为 5070 Ti 性能研究产物，不作为 Ubuntu VM 唯一交付格式。

## 9. 交付目录规范

```text
output/training_windows/handoff_v2/
├── models/
│   ├── yolo26n_8class_best.pt
│   ├── yolo26n_8class_fp32_960.onnx
│   ├── person_detector_best.pt
│   ├── person_detector_fp32_960.onnx
│   └── person_color_classifier.onnx
├── reports/
│   ├── dataset_audit.md
│   ├── dataset_audit.json
│   ├── experiment_matrix.csv
│   ├── test_metrics.json
│   ├── per_class_metrics.csv
│   ├── source_bucket_metrics.csv
│   ├── size_occlusion_metrics.csv
│   ├── pt_onnx_comparison.json
│   └── deployment_recommendation.md
├── plots/
├── clean_examples/
├── reproducibility/
│   ├── args.yaml
│   ├── results.csv
│   ├── train_commands.ps1
│   ├── export_commands.ps1
│   ├── requirements-resolved.txt
│   ├── nvidia-smi.txt
│   └── environment.md
├── MANIFEST.json
└── SHA256SUMS.txt
```

`SHA256SUMS.txt` 使用 LF，且需同时提供跨平台 Python 校验脚本。

## 10. 推荐排期

| 天 | 工作 | 交付物 |
|---:|---|---|
| D1 | 补齐 v1 可复现材料、修正动态映射测试 | reproducibility_v1、规则测试 |
| D2 | 语义审计队列、人工复核、派生 v2 | audit decisions、dataset v2 |
| D3 | E0/E1 与 P1 冒烟、长训启动 | 基线结果、训练日志 |
| D4 | P2/P3、人员 flight 补强 | person detector 候选 |
| D5 | C1/C2、轨迹颜色离线评估 | color classifier |
| D6 | E2/E3 八分类 flight/fire_truck 补强 | 8class v2 候选 |
| D7 | 冻结 test、分桶评估、PT/ONNX 导出 | 原始指标和模型 |
| D8 | 干净样例、交付包、SHA、交接报告 | handoff_v2 |

P1/P2 人员训练与 E1/E2 八分类训练可在显存允许时串行执行，数据审计、颜色裁剪和报告脚本可并行开发；不得让两个正式训练进程争抢同一张 GPU。

## 11. 停止条件

出现以下任一情况，应停止正式长训并先修复数据或环境：

- CUDA 不可用或训练回退 CPU；
- 类别顺序不一致；
- test 被训练或调参读取；
- 跨集合场景/轨迹泄漏；
- 高置信疑似漏标未审计；
- loss 出现 NaN/Inf；
- 数据路径指向原始层并准备原地修改；
- 输出目录与已有 run 同名并可能覆盖；
- 缺少完整命令、配置或日志，无法复现。

## 12. 上位机完成定义

只有满足以下条件才算本阶段完成：

1. 纠正 `suv_camo` 动态目标映射，并生成版本化派生数据；
2. 完成 flight 域和语义漏标审计；
3. 给出八分类 v2、person detector、颜色分类器的量化结果；
4. 冻结 test 未参与调参；
5. PT/ONNX 完整验证通过；
6. 原始机器可读指标、训练日志、配置和环境全部交付；
7. 干净原图示例通过；
8. 交付包 Manifest 和 SHA256 全部通过；
9. 明确推荐模型、阈值起点、已知风险和下位机回滚模型。
