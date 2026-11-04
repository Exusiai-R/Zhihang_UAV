# 红衣人员与 SUV 上位机训练交接说明

交接日期：2026-08-09  
适用环境：Windows 64 位、NVIDIA RTX 5070 Ti  
类别表不可改序：`suv_camo=6`，`person_red=7`

## 1. 先说结论

本包包含一份可直接作为旧模型基线的 12,000 张八分类数据，以及两份来自正式三机飞行的专项复核队列。基础八分类标签可信，可用于训练；专项队列中的自动真值投影和旧模型框都只是“建议”，人工确认或程序化筛选前不得直接并入训练集。

- 基础八分类：12,000 张，原切分保持为 9,600/1,200/1,200。
- 红衣人员正式飞行队列：322 张。
- SUV 正式飞行队列：942 张。
- 当前基线模型和训练报告一并交付，便于复现实验和做回归比较。

## 2. 目录含义

```text
dynamic_targets_20260809/
├── data/
│   ├── base8/                         # 可信八分类基线
│   └── review/
│       ├── person_red/                # 正式飞行红衣人员待复核队列
│       └── suv_camo/                  # 正式飞行 SUV 待复核队列
├── models/baseline/                   # 当前 n/s 的 PT 与 ONNX
├── reports/                           # 当前指标和训练建议
├── configs/                           # 类别表及便携训练配置
├── MANIFEST.jsonl                     # 每个文件的大小与 SHA256
├── SUMMARY.json                       # 数据数量和质量状态
├── SHA256SUMS.txt                     # 完整文件校验
├── README_FIRST.md                    # 本文
└── UPPER_HOST_CODEX_PROMPT.md         # 交给上位机 Codex 的任务
```

每个专项目录同时保留 `review_items.jsonl`（下位机原始路径证据）和
`review_items_portable.jsonl`（解压后可直接使用的相对路径版本）。上位机工具应读取
`review_items_portable.jsonl`；两份文件都保持只读，审核决定另写新文件。

## 3. 红衣人员数据质量

正式飞行队列来自运行 `20260809T225036Z`：

- 真值投影中出现 `person_red`：4 张；
- 当前模型输出 `person_red`：120 张；
- 有投影但模型没有输出：2 张；
- 模型输出但没有真值投影：118 张；
- 固定抽取普通背景：200 张；
- 合并去重后：322 张；
- 投影贴近图像边缘：2 张。

风险：真值投影只证明目标几何方向落入画面，不能证明没有被地形、树或其他目标遮挡。模型框也不是标签。`initial_boxes` 是投影建议框，`prediction_boxes` 是旧模型框；两者都必须保留来源身份。

现有模型在受控测试中表现尚可，但旧飞行域固定阈值下红衣人员召回只有 46.4%。正确识别后，已有正式 bag 中红衣人员定位中位误差约 2.11 米，因此当前训练重点是提高人员检出率并降低背景误报，而不是重做坐标定位。

## 4. SUV 数据质量

同一正式飞行运行中：

- 真值投影中出现 `suv_camo`：11 张；
- 当前模型输出 SUV：731 张；
- 11 张投影图全部被模型漏掉；
- 731 张模型输出均没有对应真值投影；
- 普通背景抽样：200 张；
- 合并去重后：942 张；
- 11 张投影中有 10 张短边不足 6 像素。

这批 SUV 数据的主要价值是困难负样本。11 张投影图在人工确认清晰可见之前，不能当作正样本。下一轮仍需要专门采集更近、更清晰的官方移动 SUV 正样本。

## 5. 最少复核动作

红衣人员：

1. 检查全部 4 张真值投影图，只有确实看见人体时才保留框。
2. 检查 118 张疑似误报，把确认无人的画面设为负样本。
3. 其余 200 张背景可先自动作为负样本，但至少随机抽查 50 张。

SUV：

1. 检查 11 张投影图；看不清或被遮挡时不要生成正标签。
2. 731 张疑似误报可作为困难负样本候选，先去除任何实际可见 SUV，再进入训练。
3. 对 10 张短边不足 6 像素的样本只做失败分析，不建议直接训练。

所有专项图片在复核时还要标出画面里其他可见的八分类目标。只写红衣人员或 SUV 框会把其他目标错误教成背景。

## 6. 推荐训练路线

### A. 八分类增强模型

- 以 `models/baseline/yolo26s_best.pt` 为精度基线，`yolo26n_best.pt` 为部署基线。
- 保留 `base8/train` 全部 9,600 张。
- 加入审核通过的专项正样本和困难负样本，不覆盖原数据。
- 官方正样本可提高采样权重，但连续飞行画面最多保留每秒 2 张。
- `base8/test` 必须冻结，不能参与训练或阈值选择。

### B. 人员两阶段模型

- 把 `person_white=3` 与 `person_red=7` 派生合并为一个 `person` 检测类别；原八分类标签不改。
- 人体检测后，再用人体上身裁剪训练 `red/white/unknown` 小分类器。
- 轨迹连续 3 帧后才确认，允许短时漏检，颜色按 3--5 帧投票。
- 对远距离人员比较全图 1280 推理与 2x2 局部切片，不能只报告受控数据指标。

## 7. 上位机验收门槛

- 独立官方飞行 holdout：红衣人员 Recall ≥80%，Precision ≥90%。
- 独立官方 SUV holdout：Recall ≥80%，Precision ≥90%。
- 200 张确认背景中，每一目标类别误报图片不超过 2 张。
- `base8/test` 总体 mAP50 相比当前模型下降不超过 2 个百分点。
- 其他任一类别 Recall 下降不超过 3 个百分点。
- PT 与 ONNX 同图输出一致率不低于 99%。
- 上位机远程推理 P95 不超过 100 毫秒，三路合计输出不低于 9 FPS。

这些门槛只有在独立随机场景上成立才算通过；同一连续飞行的相邻帧不能随机拆到训练集和验证集两边。

## 8. Windows 开始工作

在 PowerShell 中：

```powershell
Get-FileHash .\dynamic_targets_20260809.tar.gz -Algorithm SHA256
tar -xzf .\dynamic_targets_20260809.tar.gz
cd .\dynamic_targets_20260809
python -m pip install -U ultralytics opencv-python pillow pyyaml
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

先读取 `SUMMARY.json` 和 `UPPER_HOST_CODEX_PROMPT.md`，再生成新的版本化训练目录。不得直接修改 `data/base8`、`review_items.jsonl` 或 `review_items_portable.jsonl`。

## 9. 必须返回下位机的内容

```text
train_result_dynamic_v2/
├── models/{best.pt,best.onnx}
├── config/{dataset.yaml,model_metadata.json,thresholds.yaml}
├── reports/{dataset_audit.json,metrics.json,confusion_matrix.png,README.md}
├── predictions/{base8_test.jsonl,official_holdout.jsonl}
├── examples/
├── MANIFEST.json
└── SHA256SUMS.txt
```

报告必须列出训练数据版本、随机种子、每类 P/R/mAP、红衣人员和 SUV 专项指标、背景误报数、推理延迟、显存占用、PT/ONNX一致性和已知失败样本。
