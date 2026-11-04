# zhihang_single_uav

P0–P2 的完整安全门、三机入口、资格 runner 和当前验收状态见
[`docs/P0_P2_IMPLEMENTATION_REPORT.md`](../../docs/P0_P2_IMPLEMENTATION_REPORT.md)。

Independent ROS Noetic single-UAV baseline for `standard_vtol_0`.

The current package provides:

- read-only ROS interface probing;
- image/state/pose/clock freshness gates;
- a ROS-independent mission state machine;
- a conservative relative waypoint rectangle;
- return, controlled descent and ExtendedState-gated disarm;
- shadow command and JSON status topics;
- latched telemetry failsafe with timed AUTO.LAND escalation;
- an independently launched mission-heartbeat watchdog;
- no dependency on the broken official `custom_msgs` overlay.

It contains no detector or official score publisher yet.

The checked-in configuration is tuned for the provided resource-limited VM:
the flight controller does not deserialize full camera frames, allows the
official 1 Hz MAVROS state stream up to six seconds of scheduling jitter, and
freezes in `PREARM_HOLD` for at most eight seconds if telemetry freshness or the
perception-pipeline heartbeat briefly drops during `PRESTREAM`/`SET_OFFBOARD`.
No OFFBOARD/ARM command is emitted during the hold. Hard disconnects,
watchdog/interface faults, ARMING, and airborne telemetry faults remain
fail-closed.
`PREARM_HOLD` is part of the internal health-heartbeat contract and is always
classified as a grounded state, preventing a temporary hold from being
misclassified as a missing or malformed mission heartbeat.
The adapter publishes at most one ARM request per process and waits for the
low-rate MAVROS State acknowledgement, preventing a duplicate retry from being
misclassified when ExtendedState changes to IN_AIR first.

For fleet RETURN, the committed plan's final local waypoint is the immutable
audited hold. The freshly observed pose and RELEASE-time home define the start
and recovery envelope, but never recompute that endpoint: harmless estimator
drift between STAGE and RELEASE must not move the x=40 m hold. The corridor
builder independently verifies the frozen hold maps to world x=40 m, the
assigned transit altitude and west-facing yaw, resamples every step to at most
50 m, then writes the exact committed float tuple back as its last point. The
mission core retains its independent 1 mm endpoint check.

The pre-arm ground-velocity gate uses a fail-closed Schmitt latch. It enters
only after `xy <= 0.05 m/s` and `|z| <= 0.03 m/s` remain continuous for two
seconds. Once latched, settling noise is accepted through `xy <= 0.10 m/s` and
`|z| <= 0.10 m/s`. A vertical-only `0.15 m/s` exit is available only while a
fresh land-detector result says `ON_GROUND` and the independently latched pose
remains inside its exit envelope. Crossing the applicable exit threshold,
losing freshness, receiving
a velocity timestamp that fails the freshness/progression guard, or receiving
a non-finite velocity clears the latch and requires the full strict-entry dwell
again. Mission health JSON reports the latch state, entry/exit membership, and
the currently active band and numeric thresholds.

The grounded pose gate follows the same fail-closed contract. Position drift
must remain within 0.05 m for the full four-second entry dwell. After it
latches, bounded simulator settling is accepted through 0.20 m. Crossing that
exit boundary, exceeding the unchanged 0.20 rad yaw limit, losing raw
preflight health, or losing the pose requires a new full strict dwell.

Sequential fleet launch accepts either the original 100 m horizontal origin
clearance or a 12 m vertical departure proof while the preceding aircraft is
in `TAKEOFF` or `MISSION`. The latter prevents a low-compute simulator from leaving
the remaining VTOLs on vibrating landing gear for an extra route leg. It does
not bypass PRESTREAM, strict pre-arm motion qualification, or the independent
fleet collision controller: armed pairs still trigger HOLD below 30 m
horizontal/3 m vertical and coordinated RETURN below 15 m/3 m.

## Build

Use a clean shell and only the ROS Noetic underlay:

```bash
source /opt/ros/noetic/setup.bash
cd /home/exusiai/Desktop/zhihang_team_ws
catkin init
catkin config --extend /opt/ros/noetic
catkin build zhihang_single_uav --no-status --summarize -j2
source devel/setup.bash
```

Do not mix `catkin_make` and `catkin build` in this workspace.

## Default shadow run

Start the official simulation, communication, pose and target processes in the
manual-defined order with the team-side launcher:

```bash
cd /home/exusiai/Desktop
./deploy_zhihang.sh start
```

Every real start first stops the old ROS/Gazebo/PX4, XTDrone bridge, pose,
target-motion, recorder and team-controller processes, waits for their ports to
be released, and then starts a clean instance. Logs are kept under
`zhihang_team_ws/output/simulation/`; official directories remain read-only.

For a competition-style run, start the manual-required score bag before any
takeoff with the same command:

```bash
./deploy_zhihang.sh competition
```

Use `./deploy_zhihang.sh status` to inspect it and
`./deploy_zhihang.sh stop` for a complete shutdown. Plain `start` deliberately
does not record a bag and is only for development. After the launcher reports
all official components ready, run the shadow baseline:

```bash
source /opt/ros/noetic/setup.bash
source /home/exusiai/Desktop/zhihang_team_ws/devel/setup.bash
roslaunch zhihang_single_uav single_uav.launch
```

The default launch does not create publishers on `/xtdrone/...`. Inspect:

```bash
rostopic echo /team/single_uav/status
rostopic echo /team/single_uav/interface_report
rostopic echo /team/single_uav/shadow_cmd_pose_enu
```

## Three-UAV shadow run

After the official three-vehicle simulation and bridges are ready, start the
isolated observers with:

```bash
roslaunch zhihang_single_uav three_uav_shadow.launch
```

The fixed mappings are `/team/uav{0,1,2}` to
`/standard_vtol_{0,1,2}` and `/xtdrone/standard_vtol_{0,1,2}`. Each vehicle
has unique mission, watchdog and interface-probe node names. This launch file
cannot accept control, arm or watchdog authorization arguments: all three
mission instances remain shadow-only and the watchdog instances remain
disabled. It publishes team-side status, shadow setpoints and interface reports
only; it does not publish an official scoring message.

Example inspection:

```bash
rostopic echo /team/uav0/status
rostopic echo /team/uav1/status
rostopic echo /team/uav2/status
```

Do not reuse this launch as the future three-vehicle control entry point. That
stage needs a separate reviewed launch plus per-vehicle qualification and an
explicit fleet-level authorization gate.

## Real-control preparation (not yet flight-qualified)

No real-control flight was run while creating this baseline. Before a future
test, confirm that direct MAVROS emergency mode calls are permitted, complete a
live shadow run, and start the watchdog in a separate terminal/process:

```bash
roslaunch zhihang_single_uav safety_watchdog.launch \
  enable_watchdog:=true \
  watchdog_authorization:=GUARD_STANDARD_VTOL_0
```

Only when `/team/single_uav/watchdog/ready` is continuously true, start a new
mission process with all three immutable control gates:

```bash
roslaunch zhihang_single_uav single_uav.launch \
  enable_control:=true \
  allow_arm:=true \
  control_authorization:=ARM_STANDARD_VTOL_0
```

There is deliberately no autostart path. Review `/team/single_uav/status`, then
explicitly start:

```bash
rosservice call /team/single_uav/start
```

Request an early return while state and pose are healthy:

```bash
rosservice call /team/single_uav/return_home
```

Never perform the real-control test while another team controller publishes to
any of the seven XTDrone control inputs. The node also requires the official
communication process to be the only MAVROS raw-local setpoint publisher.

The watchdog never arms, disarms, or enters OFFBOARD. If an active mission
heartbeat disappears, it requests `AUTO.LOITER` directly through MAVROS and
then `AUTO.LAND` after five seconds. This covers mission-node crashes but cannot
cover simultaneous failure or SIGKILL of the watchdog itself; that residual
risk must be fault-injection tested before flight qualification.

## Tests

```bash
catkin build zhihang_single_uav --no-status --summarize -j2
catkin run_tests zhihang_single_uav --no-status
catkin_test_results build/zhihang_single_uav
```
