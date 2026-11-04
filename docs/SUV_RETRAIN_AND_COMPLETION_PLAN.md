# SUV 专项增强训练与完赛计划

文档日期：2026-08-09  
当前模型：`train_result/models/yolo26n_best_fp32_960.onnx`  
当前采集运行：`output/p2_campaigns/20260809T225036Z`（官方仿真中的真实移动 SUV，已封口）

## 1. 目前已经确认的问题

- 基础八分类数据有 12,000 张，其中训练 9,600、验证 1,200、冻结测试 1,200。
- 基础数据中共有 3,438 个 `suv_camo` 实例，但多数来自可控相机和目标克隆，与正式场景中的移动 SUV 画面仍有差异。
- 旧的官方飞行复核集有 1,437 张图，真值投影中只有 8 张出现 SUV，而且多数只有约 6--22 像素宽，数量不足。
- 旧模型在该复核集中的 SUV 输出主要是右侧边缘或大块背景，典型框宽 133--374 像素，和真实 SUV 的小框差异明显。
- 正式 bag 回放中，红衣人员的正确轨迹存在，但后来的远距离误检复用了同一个编号，导致旧逻辑把两段无关轨迹接在一起。
- 本轮三机采集得到 25,075 张导出画面；只有 11 张存在 SUV 真值投影，其中 10 张的短边小于 6 像素。旧模型却在 731 张没有 SUV 投影的画面中输出 SUV。
- 本轮主要价值是 731 张官方飞行域困难负样本。11 张投影图多数位于地形遮挡或图像边缘方向，人工确认前不得当作正标签。
- 三架机实际全部安全降落并上锁；运行器因落地阶段磁盘可用空间低于 8 GiB 门限而把开发采集标为失败。两个 bag 均已正常封口并记录 SHA256，因此数据证据有效，但本轮不是正式验收。

这里的“官方场景真实 SUV”指官方 `zhihang2026.world` 和官方目标运动脚本中的原始 `suv_camo`，不是团队克隆模型。它仍属于仿真数据；若需要现实世界相机拍摄的实体 SUV，必须另行提供真实无人机或相机素材。

## 2. 下位机误检拦截

当前实现采用五道检查：

1. 同一公开编号再次出现时，按首次出现时间拆成独立轨迹片段，禁止跨越长时间和长距离强行续接。
2. 轨迹至少移动 5 米，静止在原地的误识别不能作为动态目标结果。
3. 官方目标脚本速度为 1 米/秒；平均速度超过 2.5 米/秒的轨迹被拒绝。
4. 若轨迹首尾都停在同一个静态目标 15 米内，将其视为静态目标被错分成动态目标。
5. 根据相机焦距和目标距离换算检测框代表的实际尺寸。SUV 框若相当于超过 11 米对角线的物体，在进入跟踪器前被拒绝。

对本轮造成约 803--808 米定位错误的那段 SUV 背景误检回放：63 个原本能进入定位的框中，尺寸检查直接拒绝 60 个；剩余 3 个分散、低置信框无法满足 5 米连续运动条件。该结果证明两层检查需要同时保留。

只有 `suv_camo` 和 `person_red` 两类动态结果都齐全，最终动态态势消息才允许发布。这样不会用一张残缺或明显错误的图抢占官方“第一次消息”。

## 3. 本轮 SUV 数据如何整理

飞行关闭并生成完整 bag 后执行：

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash

python3 tools/p2_campaign/extract_debug_frames.py \
  output/p2_campaigns/20260809T225036Z/team.bag \
  output/suv_handoffs/20260809T225036Z \
  --empty-stride 2

python3 tools/p2_campaign/build_offline_truth_proposals.py \
  output/p2_campaigns/20260809T225036Z/team.bag \
  output/p2_campaigns/20260809T225036Z/truth.bag \
  output/p2_campaigns/20260809T225036Z/run_manifest.json \
  output/suv_handoffs/20260809T225036Z/review_metadata.jsonl \
  output/suv_handoffs/20260809T225036Z \
  --authorization EVALUATE_BAG_ONLY

python3 src/zhihang_perception_dataset/scripts/prepare_suv_review_queue.py \
  output/suv_handoffs/20260809T225036Z \
  output/dataset_workspace \
  official_suv_20260809 \
  --background-count 200 \
  --minimum-px 6

python3 tools/p2_campaign/render_situation_map.py \
  output/p2_campaigns/20260809T225036Z/team.bag \
  output/p2_campaigns/20260809T225036Z/situation_maps
```

网页会自动出现四类筛选原因：

- `suv_truth_proposal`：真值投影中有 SUV；
- `suv_missed_by_model`：画面应该有 SUV，但旧模型没识别；
- `suv_false_positive_candidate`：模型说有 SUV，但真值投影没有；
- `suv_background_sample`：普通背景抽样。

真值投影只能说明目标在相机视野方向，不能证明目标未被树、车或地形遮挡，因此不能直接作为最终标签。

## 4. 最少人工工作

人工不需要逐张检查全部飞行图，只做以下工作：

1. 检查全部清晰可见的 SUV 建议框，修正框位置；完全遮挡的删除。
2. 检查全部 `suv_false_positive_candidate`，确认画面确实没有 SUV 后设为负样本。
3. 对小于 6 像素或贴边的 SUV 设为“二次复核”，不要直接混入训练。
4. 至少随机检查 100 张已确认正样本和 100 张负样本。
5. 本轮 731 张困难负样本用于训练；本轮 11 张投影图只做困难样本分析，除非人工明确看见 SUV，否则不作为正样本。
6. 下一次必须跑完整八条航带，并采用“只在 SUV 投影进入画面时保存”的选择性采集，整轮或独立随机种子保留为 official holdout。

如果完全不做人工确认，可先做试验训练，但该模型不能直接替换比赛模型，因为遮挡框和漏标会把错误继续教给模型。

## 5. 上位机数据组合

建议派生 `zhihang_v2_suv`，不得覆盖 `base8`：

- 原 `base8/train` 9,600 张全部保留，防止其他七类能力退化；
- 加入本轮审核通过的官方 SUV 正样本；
- 加入审核通过的 SUV 背景误检负样本；
- 对官方 SUV 正样本做 3 倍采样，但同一连续画面最多保留 2 帧/秒；
- 原 1,200 张 test 保持冻结，绝不进入训练；
- 再采一轮不同随机场景，整轮作为 official holdout，禁止相邻帧随机拆到训练和验证两边。

每张训练图必须保留画面内其他可见目标的八分类标签，不能只写 SUV 框，否则其他目标会被当成背景。

## 6. 上位机训练参数

先训练精度模型，再训练轻量部署模型。Windows PowerShell 示例：

```powershell
cd <你的路径>\zhihang_team_ws
.\.venv\Scripts\Activate.ps1
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

yolo detect train `
  model=train_result/models/yolo26s_best.pt `
  data=output/training_windows/zhihang_v2_suv/dataset.yaml `
  imgsz=1280 epochs=80 patience=20 batch=8 device=0 workers=8 `
  project=output/training_windows/runs name=yolo26s_suv_v2 `
  lr0=0.002 mosaic=0.30 close_mosaic=15 mixup=0.0 copy_paste=0.0 `
  degrees=5 translate=0.08 scale=0.35 fliplr=0.5 `
  hsv_h=0.015 hsv_s=0.45 hsv_v=0.35 seed=20260809 deterministic=True

yolo detect train `
  model=train_result/models/yolo26n_best.pt `
  data=output/training_windows/zhihang_v2_suv/dataset.yaml `
  imgsz=1280 epochs=80 patience=20 batch=12 device=0 workers=8 `
  project=output/training_windows/runs name=yolo26n_suv_v2 `
  lr0=0.002 mosaic=0.30 close_mosaic=15 mixup=0.0 copy_paste=0.0 `
  degrees=5 translate=0.08 scale=0.35 fliplr=0.5 `
  hsv_h=0.015 hsv_s=0.45 hsv_v=0.35 seed=20260809 deterministic=True
```

若 12 GB 显存在 `imgsz=1280` 时不足，先把 batch 分别降到 4 和 8，不要先降低分辨率。小 SUV 对分辨率非常敏感。不要使用上下翻转，也不要使用强透视或大量拼图增强。

导出：

```powershell
yolo export model=output/training_windows/runs/yolo26s_suv_v2/weights/best.pt format=onnx imgsz=1280 opset=17 simplify=True dynamic=False
yolo export model=output/training_windows/runs/yolo26n_suv_v2/weights/best.pt format=onnx imgsz=1280 opset=17 simplify=True dynamic=False
```

## 7. 换模型前的硬性指标

- 独立官方 SUV holdout：Recall 不低于 80%，Precision 不低于 90%。
- 200 张已确认背景中，出现 SUV 误检的图片不超过 2 张。
- 冻结 base8 test 的总体 mAP50 比现有模型下降不超过 2 个百分点。
- 其他七类中任一类 Recall 下降不超过 3 个百分点。
- PT 与 ONNX 在同一批图上的框和类别一致率不低于 99%。
- 上位机远程推理 P95 不超过 100 毫秒，三路合计稳定输出不低于 9 FPS。
- 完整三机 bag 中 SUV 和红衣人员编号不变化；最终动态消息恰好包含两个类别、四个端点。
- SUV/红衣人员定位误差目标：中位数不超过 8 米，P90 不超过 15 米。

## 8. 距离正式完赛仍需完成

1. 本轮采集、离线投影和 SUV 复核队列统计已完成；当前队列为 942 张（11 张投影、731 张误检候选、200 张背景）。
2. 最少人工确认 SUV 正样本与误检负样本。
3. 上位机生成 `zhihang_v2_suv`，训练并交付 n/s 两个模型与完整指标。
4. 再采一个不同随机场景作为独立 holdout，防止只记住本轮背景。
5. 下位机替换候选 ONNX 后做短航线验证，确认实际尺寸拦截不会误删真 SUV。
6. 做一次不提前返航的完整三机覆盖，验证两类动态目标、六类静态目标、态势消息和安全降落。
7. 用完整 bag 对真值计算逐类召回、误检、定位误差、轨迹端点误差和编号稳定性。
8. 固化模型 SHA256、配置、启动命令、录屏、bag、报告和最终提交包。
