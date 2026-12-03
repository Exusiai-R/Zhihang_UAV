# Zhihang UAV

[简体中文](README.md)

Zhihang UAV is a ROS Noetic workspace for three simulated VTOL aircraft. It runs
coverage search, visual target localization, fusion across aircraft, and return
and landing through PX4/MAVROS and Gazebo/XTDrone. An eight-class ONNX detector
runs on a remote GPU.

The repository contains the Python mission stack, data collection and annotation
tools, detector training support, deployment scripts, model weights, and one
recorded simulation campaign. See the
[results and limitations](#recorded-results-and-limitations) and
[Chinese final report](reports/最终成果报告.md).

## System overview

![System architecture](docs/architecture.svg)

<details>
<summary>Mermaid source</summary>

```text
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

</details>

| Component | Implementation |
| --- | --- |
| Mission execution | Coverage routes, staged fleet dispatch, mission health checks, return and landing |
| Perception | Three latest-frame queues, remote GPU inference, model identity checks and stale-result rejection |
| Localization | Camera intrinsics/extrinsics, interpolated vehicle poses, ray intersection with a horizontal plane |
| Fusion | Class-aware static association and confirmation; constant-velocity Kalman tracking |
| Evaluation | Separate recorded target-truth data, offline matching, synchronization audits and run manifests |

The [formal launcher](scripts/start_team_competition.sh) supports remote CUDA,
local CUDA, and local CPU backends. The recorded run used Windows remote CUDA.
The launcher checks local CUDA availability before dispatch.

## Requirements

The simulation requires Ubuntu 20.04, ROS Noetic, and the competition-provided
PX4/XTDrone/Gazebo world with its MAVROS interfaces. Install the simulator
separately and build this repository as its own catkin workspace.

- Build tooling: `catkin_tools` and dependencies declared in each `package.xml`.
- ROS runtime: Python 3.8 with access to `rospy`, `cv_bridge`, NumPy and OpenCV.
  The recorded environment uses the
  [collector/runtime lock file](src/zhihang_perception_dataset/requirements-collector.lock).
- Remote inference host: Windows, Python 3.11, an NVIDIA CUDA-capable GPU, and the
  [pinned server dependencies](upper_host_cuda/requirements-windows-cuda.txt).
- Reserve at least 12 GB of free disk space before a full recorded run, as
  specified in the usage guide.

The checkout excludes the official simulator assets and raw ROS bags. The JSON
reports can be read without ROS.

## Build

From the repository root, in a clean ROS Noetic shell:

```bash
source /opt/ros/noetic/setup.bash
catkin init
catkin config --extend /opt/ros/noetic
catkin build --no-status --summarize -j2
source devel/setup.bash
```

Use `catkin build` throughout this workspace. Once the official simulation and
communication/pose bridges are running, start the observers with:

```bash
roslaunch zhihang_single_uav three_uav_shadow.launch
```

The observers publish status and shadow setpoints. The formal launcher starts
the full mission and dispatches the simulated aircraft.

## Run with remote GPU inference

1. On the Windows GPU host, open PowerShell in `upper_host_cuda/`:

   ```powershell
   .\setup_windows.ps1
   .\start_server.ps1
   ```

   The server uses `model/yolo26s_realview_v2_epoch60.onnx` and TCP port 8765.
   See the [server guide](upper_host_cuda/README.md) for its health endpoint.

2. On Ubuntu, copy the model from `upper_host_cuda/model/` to the directory
   expected by the formal launcher:

   ```bash
   MODEL_DIR="train_result/8.11/zhihang_model8_v2_realview_train_result_20260811/models"
   mkdir -p "$MODEL_DIR"
   cp -n upper_host_cuda/model/yolo26s_realview_v2_epoch60.onnx "$MODEL_DIR/"
   sha256sum "$MODEL_DIR/yolo26s_realview_v2_epoch60.onnx"
   ```

   Expected SHA256:
   `d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9`.
   The launcher checks the model hash before dispatch.

3. Prepare a ROS-compatible Python environment using the lock file above and
   pass its interpreter with `--python`. The recorded deployment used
   `~/zhihang_envs/dataset_py38/bin/python3`.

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

   The deployment script defaults to `~/PX4_Firmware` and `~/XTDrone`; set
   `PX4_ROOT` and `XTDRONE_ROOT` to use other locations. It restarts existing
   simulation processes, so use a dedicated session and archive any existing
   `score1.bag` before starting.

The launcher checks the simulator, scoring recorder, model identity, and fleet
readiness before dispatch. Development truth-sampling processes must be stopped
in this mode. Once all aircraft have landed and disarmed,
`bash deploy/deploy_zhihang.sh stop` closes the simulation and recorder.

See [正式启动流程](deploy/正式启动流程.md) and
[软件使用说明](reports/04_软件使用说明.md) for the full procedure. The
[local CUDA guide](docs/LOCAL_CUDA_DEPLOYMENT.md) covers the local backend, which
requires a separate environment compatibility check.

## Tests

The packages contain algorithm and ROS integration tests, with fault-injection
tools under the tools directory. To test fusion in a built ROS workspace:

```bash
catkin test zhihang_target_fusion --no-status
catkin_test_results build/zhihang_target_fusion
```

The [offline evaluator](tools/offline_eval/README.md) takes closed team/truth
bags and their run manifest. Supply the raw bags separately to recompute the
recorded metrics.

## Recorded results and limitations

Run `20260815T120025Z` used the epoch-60 ONNX model on a Windows RTX 5070 Ti
inference host. Its recorded source commit is
`7010fa6c6e76218d9e2a38683c02187592a66bde`. The results below come from this
single run and apply to that revision.

| Measurement | Recorded result |
| --- | --- |
| Static targets confirmed | 6 of 6 |
| Static localization error | Median 2.77 m; P90 6.86 m |
| Static duplicates / incorrect merges | 0 / 0 |
| Red-person track | 15 associated samples; 0 ID switches and 0 fragments |
| Image/pose synchronization validity | 99.95%; pose-gap P95 36.31 ms |
| Per-UAV terminal summaries | All three report `COMPLETE`, landed and disarmed |

Sources: [offline metrics](evidence/离线核验/report.json),
[flight summaries](evidence/飞行摘要/), [run manifest](evidence/run_manifest.json),
and [final report](reports/最终成果报告.md).

Overall acceptance failed. The campaign runner hit its disk-reserve limit, and
offline evaluation failed because it found no reliable SUV trajectory. The
flight summaries and both verdicts are retained with the run evidence.

The maps include an unreliable SUV line produced by weak-candidate completion.
The current formal launcher disables that fallback. Localization assumes a
horizontal ground plane. No repeated-trial statistics, terrain-generalization
tests, or physical-flight results are included.

## Repository layout

| Path | Contents |
| --- | --- |
| [src/](src/) | Mission control, fleet management, perception, localization, fusion and ROS messages |
| [upper_host_cuda/](upper_host_cuda/) | Windows inference server, pinned dependencies and ONNX model |
| [scripts/](scripts/) / [deploy/](deploy/) | Team launchers, campaign utilities and simulator deployment |
| [tools/](tools/) | Offline evaluation, route analysis, fault injection and supporting utilities |
| [evidence/](evidence/) | Run manifests, logs, per-UAV summaries and offline metrics |
| [reports/](reports/) | Chinese design, test, usage and final reports; situation maps |

Development documents:
[training workplan](docs/UPPER_HOST_TRAINING_WORKPLAN.md),
[development plan](docs/LOWER_HOST_NEXT_DEVELOPMENT_PLAN.md), and
[implementation status](docs/LOWER_HOST_IMPLEMENTATION_STATUS.md).
Some package READMEs describe older development stages. The formal launcher and
final report specify the recorded campaign configuration.

## Dependencies and license

Upstream dependencies include ROS Noetic, PX4, MAVROS, Gazebo/XTDrone, Ultralytics,
ONNX Runtime, NumPy and OpenCV. Their authors retain the rights to their work.
The package manifests declare `Proprietary`. This repository grants no separate
open-source license for the team code or model.


