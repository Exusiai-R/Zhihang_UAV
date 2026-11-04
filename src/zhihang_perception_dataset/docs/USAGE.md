# Offline dataset collection

This package is deliberately separate from production perception and scoring.
It may read Gazebo truth only when the explicit `GENERATE_DATASET_ONLY` token is
provided. It never publishes a flight-control or official scoring topic.

## Unified workspace and manual review

The active dataset is stored in:

```text
/home/exusiai/Desktop/zhihang_team_ws/output/dataset_workspace
```

Start the local review UI:

```bash
cd /home/exusiai/Desktop/zhihang_team_ws
./src/zhihang_perception_dataset/scripts/start_dataset_review.sh
```

Open `http://127.0.0.1:8765/`. Green boxes are offline proposals, red boxes are
old-model predictions, and blue boxes are manual results. Decisions are stored
under `review/decisions`; the frozen `base8` labels are never edited in place.

Validate the workspace:

```bash
/home/exusiai/zhihang_envs/dataset_py38/bin/python3 \
  src/zhihang_perception_dataset/scripts/validate_dataset_workspace.py \
  --workspace output/dataset_workspace
```

## Collector environment

```bash
/home/exusiai/Desktop/zhihang_team_ws/src/zhihang_perception_dataset/scripts/setup_dataset_env.sh
source /home/exusiai/zhihang_envs/dataset_py38/bin/activate
source /opt/ros/noetic/setup.bash
source /home/exusiai/Desktop/zhihang_team_ws/devel/setup.bash
```

## Controlled smoke collection

Stop the competition simulation first; this launch owns the ROS/Gazebo master.

```bash
roslaunch zhihang_perception_dataset projection_calibration.launch \
  gui:=true offline_truth_authorization:=GENERATE_DATASET_ONLY

roslaunch zhihang_perception_dataset controlled_collection.launch \
  gui:=true target_count:=100 \
  offline_truth_authorization:=GENERATE_DATASET_ONLY
```

After inspection, use `target_count:=200` for the capacity gate and finally
`target_count:=9600`. Existing sample IDs are not overwritten.

## Flight-domain collection with team clones

Start the official simulation and single-UAV mission normally, then run four
600-frame passes with distinct IDs:

```bash
roslaunch zhihang_perception_dataset flight_collection.launch \
  run_id:=run0 target_count:=600 \
  offline_truth_authorization:=GENERATE_DATASET_ONLY
```

The collector spawns one team-owned clone per class along the configured
single-UAV route, but never sends a control or scoring message. It projects the
known clone geometry from the Gazebo camera-link pose, saves at no more than
5 Hz and rejects consecutive perceptual near-duplicates.

After the 200-frame gate, estimate full-dataset storage before continuing:

```bash
rosrun zhihang_perception_dataset estimate_capacity.py \
  /home/exusiai/Desktop/zhihang_team_ws/output/datasets/zhihang_v1
```

## Finalize and validate

```bash
rosrun zhihang_perception_dataset finalize_dataset.py \
  /home/exusiai/Desktop/zhihang_team_ws/output/datasets/zhihang_v1
rosrun zhihang_perception_dataset validate_dataset.py \
  /home/exusiai/Desktop/zhihang_team_ws/output/datasets/zhihang_v1 \
  --expected 12000 --class-balance-tolerance 0.05
```

Never source or launch this package in the formal competition process.

## External GPU handoff

Install the driver-matched PyTorch build first, then
`pip install -r requirements-train.txt`. From the unpacked dataset root:

```bash
yolo detect train cfg=train_yolo26s.yaml data=/path/to/zhihang_v1/dataset.yaml
yolo detect train cfg=train_yolo26n.yaml data=/path/to/zhihang_v1/dataset.yaml
yolo export model=training_runs/yolo26s_zhihang_v1/weights/best.pt format=onnx imgsz=960 simplify=True
yolo export model=training_runs/yolo26n_zhihang_v1/weights/best.pt format=onnx imgsz=960 simplify=True
```

Back on the VM, benchmark each static ONNX with the isolated interpreter:

```bash
/home/exusiai/zhihang_envs/dataset_py38/bin/python \
  $(rospack find zhihang_perception_dataset)/scripts/benchmark_onnx.py \
  model.onnx /home/exusiai/Desktop/zhihang_team_ws/output/datasets/zhihang_v1 \
  --output benchmark.json
```
