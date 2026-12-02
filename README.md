# Zhihang UAV — Multi-UAV Perception and Mission Coordination

A ROS Noetic project for three simulated VTOL aircraft performing coverage search,
visual target localization, cross-UAV fusion, and autonomous return and landing.
It combines a Python mission stack with PX4/MAVROS, Gazebo/XTDrone, and an
eight-class ONNX detector served by a remote GPU.

The repository includes application code, deployment scripts, model weights,
and evidence from one recorded simulation campaign. Start with the
[results and limitations](#recorded-results-and-limitations) or the
[Chinese final report](reports/最终成果报告.md).

## Project scope and personal contribution

Ran Zhang's work in this project covers:

- Integrating the three-UAV ROS/PX4/MAVROS/Gazebo workflow for search, perception,
  target fusion, and mission recovery.
- Collecting and annotating simulation images, training an eight-class detector,
  and deploying asynchronous remote CUDA inference through ONNX Runtime.
- Aligning image detections with vehicle poses, implementing geometric target
  localization and Kalman-filter-based tracking, and evaluating recorded runs.

PX4, MAVROS, Gazebo, XTDrone, and the detector framework are upstream components.
The project-specific work is the perception, coordination, fusion, integration,
and evaluation built around them. This repository documents the simulation
system; the results below do not establish physical-flight performance.

## System overview

```mermaid
flowchart TD
    A["Three camera streams"] --> B["Latest-frame queues and ONNX inference"]
    P["MAVROS vehicle poses"] --> C["Timestamp alignment and geometric localization"]
    B --> C
    C --> D["Static fusion and dynamic tracking"]
    D --> E["Target outputs and recorded evaluation"]
    F["Fleet coverage planner"] --> G["Per-UAV mission controllers"]
    G --> H["PX4 via MAVROS and XTDrone"]
    H --> P
```

| Component | Implementation |
| --- | --- |
| Mission execution | Coverage routes, staged fleet dispatch, mission health checks, return and landing |
| Perception | Three latest-frame queues, remote GPU inference, model identity checks and stale-result rejection |
| Localization | Camera intrinsics/extrinsics, interpolated vehicle poses, ray intersection with a horizontal plane |
| Fusion | Class-aware static association and confirmation; constant-velocity dynamic tracking |
| Evaluation | Separate recorded target-truth data, offline matching, synchronization audits and run manifests |

The [formal launcher](scripts/start_team_competition.sh) supports remote CUDA,
local CUDA, and local CPU backends. The recorded campaign used **Windows remote
CUDA**. Local CUDA availability is checked explicitly before dispatch.

## Recorded results and limitations

These figures describe **one simulation run**, `20260815T120025Z`, using the
epoch-60 ONNX model and a Windows RTX 5070 Ti inference host. The run manifest
records source commit `7010fa6c6e76218d9e2a38683c02187592a66bde`; these are
historical results, not a fresh test of the current branch.

| Measurement | Recorded result |
| --- | --- |
| Static targets confirmed | 6 of 6 |
| Static localization error | Median **2.77 m**; P90 **6.86 m** |
| Static duplicates / incorrect merges | 0 / 0 |
| Red-person track | 15 associated samples; 0 ID switches and 0 fragments |
| Image/pose synchronization validity | 99.95%; pose-gap P95 36.31 ms |
| Per-UAV terminal summaries | All three report `COMPLETE`, landed and disarmed |

Sources: [offline metrics](evidence/离线核验/report.json),
[flight summaries](evidence/飞行摘要/), [run manifest](evidence/run_manifest.json),
and [final report](reports/最终成果报告.md).

**Overall acceptance did not pass:** the campaign runner hit its disk-reserve
limit, and offline acceptance failed because a reliable SUV trajectory was missing.
The flight summaries and both verdicts remain available in the evidence.

The historical maps retain an unreliable SUV line from weak-candidate completion;
the current formal launcher disables that fallback. Localization assumes a
horizontal ground plane. Repeated-trial statistics, terrain generalization, and
physical-flight validation remain outside the evidence reported here.

## Environment and dependencies

The documented simulation environment is **Ubuntu 20.04 + ROS Noetic**, with the
competition-provided PX4/XTDrone/Gazebo world and MAVROS interfaces. Install that
environment separately; this repository is a separate catkin workspace.

- Build tooling: `catkin_tools` and dependencies declared in each `package.xml`.
- ROS runtime: Python 3.8 with access to `rospy`, `cv_bridge`, NumPy and OpenCV.
  The recorded environment uses the
  [collector/runtime lock file](src/zhihang_perception_dataset/requirements-collector.lock).
- Remote inference host: Windows, Python 3.11, an NVIDIA CUDA-capable GPU, and the
  [pinned server dependencies](upper_host_cuda/requirements-windows-cuda.txt).
- A full recorded run needs substantial free disk space; the usage guide asks
  for at least 12 GB before starting.

The official simulator assets and raw ROS bags are not included in this checkout.
The checked-in JSON reports can be inspected without running ROS.

## Build and inspect

From the repository root, in a clean ROS Noetic shell:

```bash
source /opt/ros/noetic/setup.bash
catkin init
catkin config --extend /opt/ros/noetic
catkin build --no-status --summarize -j2
source devel/setup.bash
```

Use `catkin build` consistently in this workspace. After starting the official
simulation and communication/pose bridges, the observer-only entry point is:

```bash
roslaunch zhihang_single_uav three_uav_shadow.launch
```

It publishes status and shadow setpoints. The separate formal launcher below
starts the full mission and dispatches the simulated aircraft.

## Run the documented remote-GPU configuration

1. On the Windows GPU host, open PowerShell in `upper_host_cuda/`:

   ```powershell
   .\setup_windows.ps1
   .\start_server.ps1
   ```

   The server uses `model/yolo26s_realview_v2_epoch60.onnx` and TCP port 8765.
   See the [server guide](upper_host_cuda/README.md) for its health endpoint.

2. On Ubuntu, make the model available at the location required by the formal
   launcher. The tracked copy currently lives under `upper_host_cuda/model/`:

   ```bash
   MODEL_DIR="train_result/8.11/zhihang_model8_v2_realview_train_result_20260811/models"
   mkdir -p "$MODEL_DIR"
   cp -n upper_host_cuda/model/yolo26s_realview_v2_epoch60.onnx "$MODEL_DIR/"
   sha256sum "$MODEL_DIR/yolo26s_realview_v2_epoch60.onnx"
   ```

   Expected SHA256:
   `d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9`.
   The launcher enforces this identity before dispatch.

3. Prepare a ROS-compatible Python environment using the lock file above.
   Pass its interpreter explicitly with `--python`; the original deployment
   used `~/zhihang_envs/dataset_py38/bin/python3`.

4. From the built workspace, start the official simulator and scoring recorder,
   then the team stack. Replace `WINDOWS_HOST` with the inference host address:

   ```bash
   export TEAM_WS="$PWD"
   bash deploy/deploy_zhihang.sh competition
   bash scripts/start_team_competition.sh \
     --backend remote \
     --server-url http://WINDOWS_HOST:8765 \
     --python "$HOME/zhihang_envs/dataset_py38/bin/python3"
   ```

   The deployment script uses `~/PX4_Firmware` and `~/XTDrone` by default
   (`PX4_ROOT` and `XTDRONE_ROOT` override them). It restarts existing simulation
   processes. Use a dedicated simulation session and archive an existing
   `score1.bag` before a new run.

The formal launcher checks simulation prerequisites, the active scoring recorder,
model identity, and fleet readiness before starting the mission. Keep development
truth-sampling processes closed for this mode. After all aircraft are landed and
disarmed, `bash deploy/deploy_zhihang.sh stop` closes the simulation and recorder.

For the complete procedure, see [正式启动流程](deploy/正式启动流程.md) and
[软件使用说明](reports/04_软件使用说明.md). The
[local CUDA guide](docs/LOCAL_CUDA_DEPLOYMENT.md) describes the alternative backend;
its environment compatibility must be checked separately.

## Tests and evidence

The packages include algorithm tests, ROS integration tests, and fault-injection
tools. For example, in the built ROS workspace:

```bash
catkin test zhihang_target_fusion --no-status
catkin_test_results build/zhihang_target_fusion
```

The [offline evaluator](tools/offline_eval/README.md) accepts closed team/truth
bags and their run manifest. Raw bags must be supplied separately to recompute
the reported metrics.

## Repository guide

| Path | Contents |
| --- | --- |
| [src/](src/) | Mission control, fleet management, perception, localization, fusion and ROS messages |
| [upper_host_cuda/](upper_host_cuda/) | Windows inference server, pinned dependencies and ONNX model |
| [scripts/](scripts/) / [deploy/](deploy/) | Team launchers, campaign utilities and simulator deployment |
| [tools/](tools/) | Offline evaluation, route analysis, fault injection and supporting utilities |
| [evidence/](evidence/) | Run manifests, logs, per-UAV summaries and offline metrics |
| [reports/](reports/) | Chinese design, test, usage and final reports; situation maps |

Earlier implementation documents remain available:
[training workplan](docs/UPPER_HOST_TRAINING_WORKPLAN.md),
[development plan](docs/LOWER_HOST_NEXT_DEVELOPMENT_PLAN.md), and
[implementation status](docs/LOWER_HOST_IMPLEMENTATION_STATUS.md).
Some package READMEs describe earlier development stages; use the formal launcher
and recorded report above for the documented campaign configuration.

## Attribution and licensing

This project depends on ROS Noetic, PX4, MAVROS, Gazebo/XTDrone, Ultralytics,
ONNX Runtime, NumPy and OpenCV. Their authors retain the rights to their work.
The project package manifests currently declare `Proprietary`; this repository
does not grant a separate open-source license for the team code or model.

