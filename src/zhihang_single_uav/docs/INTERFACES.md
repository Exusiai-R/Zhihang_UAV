# Single-UAV interface contract

The package is independent from PX4, XTDrone and `zhihang_ws`. It does not
include an official launch file and does not depend on `custom_msgs`.

## Official inputs

| Topic | Type | Purpose |
|---|---|---|
| `/standard_vtol_0/mavros/state` | `mavros_msgs/State` | Link, mode and armed feedback |
| `/standard_vtol_0/mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Vehicle pose |
| `/standard_vtol_0/mavros/extended_state` | `mavros_msgs/ExtendedState` | ON_GROUND confirmation |
| `/standard_vtol_0/camera/image_raw` | `sensor_msgs/Image` | Image liveness |
| `/standard_vtol_0/camera/camera_info` | `sensor_msgs/CameraInfo` | Camera contract and liveness |

## Official outputs, real-control mode only

| Topic | Type | Purpose |
|---|---|---|
| `/xtdrone/standard_vtol_0/cmd_pose_enu` | `geometry_msgs/Pose` | ENU position setpoint |
| `/xtdrone/standard_vtol_0/cmd` | `std_msgs/String` | HOVER/OFFBOARD/ARM/DISARM/failsafe mode |

No official output publisher is created in the default shadow mode.

## Team-only outputs and services

```text
/team/single_uav/shadow_cmd_pose_enu  geometry_msgs/Pose
/team/single_uav/mission_state        std_msgs/String
/team/single_uav/status               std_msgs/String (JSON)
/team/single_uav/interface_report     std_msgs/String (JSON)
/team/single_uav/start                std_srvs/Trigger
/team/single_uav/return_home          std_srvs/Trigger
/team/single_uav/watchdog/ready       std_msgs/Bool
/team/single_uav/watchdog/tripped     std_msgs/Bool (latched)
/team/single_uav/watchdog/status      std_msgs/String (JSON)
```

## Safety invariants

1. Real control is fixed at process startup and needs `enable_control`,
   `allow_arm`, and the exact vehicle token.
2. The default launch creates no publisher on an XTDrone command topic.
3. A mission additionally needs a fresh independent watchdog heartbeat, two
   seconds of stable preflight, and an explicit `/team/single_uav/start` call.
4. The node refuses takeover if its first MAVROS state is already armed.
5. ARM is only allowed from `ARMING` after OFFBOARD feedback.
6. DISARM requires MAVROS ExtendedState `ON_GROUND` and a low, home-local pose.
   At low altitude the normal landing path requests `AUTO.LAND`, because holding
   a ground-height OFFBOARD position can prevent PX4 from declaring touchdown.
7. Critical telemetry loss enters a latched failsafe, then escalates to
   AUTO.LAND. Recovery cannot resume or re-arm the vehicle.
8. Camera-only loss returns home while pose and MAVROS state remain healthy.
9. The package never subscribes to `/gazebo/model_states` and never publishes
   an official scoring topic.
10. All seven XTDrone control inputs are checked for competing publishers, and
    only `/standard_vtol_0_communication` may publish MAVROS raw-local targets.
11. The separately launched watchdog calls only the MAVROS SetMode service and
    never publishes a competing XTDrone command topic.

The 2.5 s State freshness timeout is intentionally longer than the approximately
1 Hz State stream measured in the supplied `score1.bag`; it should be calibrated
again with `rostopic hz` during a live official simulation.
