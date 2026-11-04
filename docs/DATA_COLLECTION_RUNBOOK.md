# 三机专项补采操作说明

更新日期：2026-08-10

## 1. 两个已经纠正的问题

`extract_debug_frames.py --empty-stride 0`只保留“模型有输出”的图，不等于只保留真值目标入画图。SUV漏检时，最需要的正样本会被丢弃。SUV和红衣人员专项必须改用`extract_truth_target_frames.py`。

官方`XTDrone/zhihang2026/model_state.py`使用Python随机数生成布局，但没有公开seed参数。团队不得修改官方脚本。因此独立性不能靠声称某个seed保证，而要对每轮第一个离线真值快照计算`scene_fingerprint.sha256`；训练轮与holdout的哈希必须不同。

## 2. 磁盘门槛

数据补采模式在起飞前要求至少20GiB可用空间，容量预测和飞行过程持续保留16GiB。任何一个条件不满足都会在起飞前停止或触发安全返航，不得绕过。

## 3. 启动一轮完整补采

```bash
cd /home/exusiai/Desktop/zhihang_team_ws
source /opt/ros/noetic/setup.bash
source devel/setup.bash

python3 scripts/run_three_uav_p2_campaign.py \
  --dataset-collection \
  --collection-label suv_train_01 \
  --perception-backend remote \
  --remote-server-url http://192.168.52.1:8765
```

该模式：

- 正常清理旧仿真进程；
- 使用官方world和官方目标运动脚本；
- 三架机完整执行8条航带；
- 录制三路开发图像、检测结果、飞行状态和隔离真值bag；
- 正常降落、上锁、封口bag并生成`SHA256SUMS.txt`；
- 写入`scene_fingerprint.json`；
- 永久标记为`non_qualification_dataset_collection`，不能冒充比赛验收。

## 4. SUV专项提取

```bash
python3 tools/p2_campaign/extract_truth_target_frames.py \
  output/p2_campaigns/<RUN_ID>/team.bag \
  output/p2_campaigns/<RUN_ID>/truth.bag \
  output/p2_campaigns/<RUN_ID>/run_manifest.json \
  output/dataset_handoffs/<RUN_ID>_suv \
  --target suv_camo \
  --minimum-px 12 \
  --maximum-distance-m 150 \
  --maximum-hz 5 \
  --edge-margin-px 2 \
  --authorization EVALUATE_BAG_ONLY
```

输出只包含满足像素、距离和完整入画门槛的SUV投影帧；每张图的建议标签仍包含画面中所有八分类目标。投影不能判断树木、地形或车辆遮挡，因此仍需人工确认。

## 5. 红衣人员专项提取

分别执行三个距离档；输出目录不得相同：

```bash
# 近距30--60m
python3 tools/p2_campaign/extract_truth_target_frames.py <team.bag> <truth.bag> <run_manifest.json> <out_near> \
  --target person_red --minimum-px 32 --maximum-distance-m 60 --maximum-hz 5 \
  --edge-margin-px 2 --authorization EVALUATE_BAG_ONLY

# 中距60--100m和远距100--150m需在导出后按metadata中的distance_m再做下界筛选；
# 不能只用maximum-distance把近距样本混入中远距配额。
```

当前工具负责可靠提取和记录实际距离；距离分档统计由后处理清单生成。不要为了凑数量把同一连续时段的近重复帧全部计入。

## 6. 完整holdout

holdout整轮先用普通导出器均匀保留模型空帧：

```bash
python3 tools/p2_campaign/extract_debug_frames.py \
  output/p2_campaigns/<RUN_ID>/team.bag \
  output/dataset_handoffs/<RUN_ID>_holdout \
  --empty-stride 2

python3 tools/p2_campaign/build_offline_truth_proposals.py \
  output/p2_campaigns/<RUN_ID>/team.bag \
  output/p2_campaigns/<RUN_ID>/truth.bag \
  output/p2_campaigns/<RUN_ID>/run_manifest.json \
  output/dataset_handoffs/<RUN_ID>_holdout/review_metadata.jsonl \
  output/dataset_handoffs/<RUN_ID>_holdout \
  --authorization EVALUATE_BAG_ONLY
```

整轮holdout禁止参加训练、早停、阈值选择和困难样本挖掘。相邻帧不得随机拆分。

## 7. 每轮验收

- `campaign_report.json`状态为`DATASET_COLLECTION_CLOSED_NON_QUALIFYING`；
- 三机最终均`armed=false`且`ON_GROUND`；
- `team.bag`与`truth.bag`均已关闭且`SHA256SUMS.txt`校验通过；
- 本轮`scene_fingerprint.sha256`未在其他训练/holdout轮中出现；
- SUV训练轮去重后至少500张清晰可见且短边不小于12像素；
- SUV holdout至少300张，且scene fingerprint与训练轮不同；
- 红衣人员按距离、遮挡和场景分档统计；
- 每张加入训练的图保留所有可见八分类标签；
- 磁盘仍有至少16GiB可用空间。

如果一轮完整航线仍得不到足够SUV正样本，不得重复同一布局硬凑相邻帧；应启动新布局，或另行设计严格隔离的数据采集航线。正式参赛程序不得读取真值。

