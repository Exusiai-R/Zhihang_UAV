#!/usr/bin/env python3
"""Safety-gated ROS adapter for the single-UAV mission core."""

import json
import math
import os
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rosgraph
import rospy
from geometry_msgs.msg import Pose, PoseStamped, TransformStamped, TwistStamped
from mavros_msgs.msg import ExtendedState, State
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger, TriggerResponse
from zhihang_perception_msgs.msg import PipelineHealth
from zhihang_perception_msgs.msg import TargetTrackArray
from zhihang_fleet_msgs.msg import FleetProgress, FleetUavStatus
from zhihang_fleet_msgs.srv import (
    CommitPlan,
    CommitPlanResponse,
    Directive,
    DirectiveRequest,
    DirectiveResponse,
    Release,
    ReleaseResponse,
    StagePlan,
    StagePlanResponse,
)

from zhihang_single_uav.mission_core import (
    MissionController,
    MissionParameters,
    MissionState,
    PoseTarget,
    RosTimeStampGuard,
    Telemetry,
    waypoints_from_dicts,
)
from zhihang_single_uav.flight_recorder import FlightRecorder, write_run_manifest
from zhihang_single_uav.provenance import build_run_manifest
from zhihang_single_uav.fleet_route import (
    FleetPlanStore,
    MapPoint,
    MapSegment,
    RigidTransform,
    TRANSIT_ALTITUDES_M,
    build_local_fleet_plan,
    build_local_return_corridor,
)


# Fleet legs are resampled into <=50 m targets.  These simulation-endurance
# bounds deliberately outlive severe VM stalls; the 2100 s competition budget
# in the coordinator remains the outer mission limit.
FLEET_WAYPOINT_TIMEOUT_SEC = 900.0
FLEET_PROGRESS_TIMEOUT_SEC = 300.0
FLEET_RETURN_TIMEOUT_SEC = 1800.0


def strict_bool_param(name: str, default: bool) -> bool:
    value = rospy.get_param(name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be an XML-RPC boolean, not {type(value).__name__}")
    return value


def fleet_adapter_is_authorized(
    uav_id: int,
    enable_fleet_interface: bool,
    control_authorized: bool,
    token: str,
) -> bool:
    """Require an independent, UAV-specific fleet-adapter authorization."""

    if type(enable_fleet_interface) is not bool or type(control_authorized) is not bool:
        return False
    return (
        uav_id in (0, 1, 2)
        and enable_fleet_interface
        and control_authorized
        and token == "ADAPT_STANDARD_VTOL_{}".format(uav_id)
    )


class SingleUavMissionNode:
    CONTROL_TOKENS = {
        0: "ARM_STANDARD_VTOL_0",
        1: "ARM_STANDARD_VTOL_1",
        2: "ARM_STANDARD_VTOL_2",
    }

    def __init__(self) -> None:
        rospy.init_node("zhihang_single_uav")
        self.lock = threading.RLock()

        self.uav_id = int(rospy.get_param("~uav_id", 0))
        self.vehicle_ns = str(rospy.get_param("~vehicle_ns", f"/standard_vtol_{self.uav_id}"))
        self.command_ns = str(rospy.get_param("~command_ns", f"/xtdrone/standard_vtol_{self.uav_id}"))
        self.team_ns = str(rospy.get_param("~team_ns", "/team/single_uav")).rstrip("/")
        if not self.team_ns.startswith("/") or not self.team_ns:
            raise ValueError("team_ns must be a non-empty absolute ROS namespace")
        self.rate_hz = float(rospy.get_param("~setpoint_rate_hz", 20.0))
        if not math.isfinite(self.rate_hz) or self.rate_hz < 10.0 or self.rate_hz > 50.0:
            raise ValueError("setpoint_rate_hz must be in [10, 50]")

        self.state_timeout = float(rospy.get_param("~state_timeout_sec", 2.5))
        self.pose_timeout = float(rospy.get_param("~pose_timeout_sec", 0.5))
        self.image_timeout = float(rospy.get_param("~image_timeout_sec", 1.0))
        self.camera_info_timeout = float(rospy.get_param("~camera_info_timeout_sec", 2.0))
        self.extended_state_timeout = float(rospy.get_param("~extended_state_timeout_sec", 2.5))
        self.stamp_future_tolerance = float(
            rospy.get_param("~stamp_future_tolerance_sec", 0.25)
        )
        self.clock_timeout = float(rospy.get_param("~clock_timeout_sec", 0.5))
        self.graph_timeout = float(rospy.get_param("~graph_timeout_sec", 2.5))
        self.watchdog_timeout = float(rospy.get_param("~watchdog_timeout_sec", 0.5))
        self.prearm_health_loss_grace = float(
            rospy.get_param("~prearm_health_loss_grace_sec", 8.0)
        )
        self.preflight_stable_duration = float(rospy.get_param("~preflight_stable_sec", 2.0))
        self.preflight_position_tolerance = float(
            rospy.get_param("~preflight_position_tolerance", 0.5)
        )
        self.preflight_position_exit_tolerance = float(
            rospy.get_param("~preflight_position_exit_tolerance", 1.0)
        )
        self.preflight_yaw_tolerance = float(
            rospy.get_param("~preflight_yaw_tolerance", 0.2)
        )
        self.velocity_timeout = float(
            rospy.get_param("~prearm_velocity_timeout_sec", 1.0)
        )
        self.prearm_velocity_stable_duration = float(
            rospy.get_param("~prearm_velocity_stable_sec", 2.0)
        )
        self.prearm_velocity_xy_tolerance = float(
            rospy.get_param("~prearm_velocity_xy_tolerance_mps", 0.05)
        )
        self.prearm_velocity_z_tolerance = float(
            rospy.get_param("~prearm_velocity_z_tolerance_mps", 0.03)
        )
        self.prearm_velocity_xy_exit_tolerance = float(
            rospy.get_param("~prearm_velocity_xy_exit_tolerance_mps", 0.10)
        )
        self.prearm_velocity_z_exit_tolerance = float(
            rospy.get_param("~prearm_velocity_z_exit_tolerance_mps", 0.10)
        )
        self.prearm_velocity_z_pose_corroborated_exit_tolerance = float(
            rospy.get_param(
                "~prearm_velocity_z_pose_corroborated_exit_tolerance_mps", 0.15
            )
        )
        self.fleet_origin_clear_vertical_m = float(
            rospy.get_param("~fleet_origin_clear_vertical_m", 12.0)
        )
        if (
            not math.isfinite(self.preflight_position_tolerance)
            or self.preflight_position_tolerance <= 0.0
        ):
            raise ValueError("preflight_position_tolerance must be positive")
        if (
            not math.isfinite(self.preflight_position_exit_tolerance)
            or self.preflight_position_exit_tolerance
            <= self.preflight_position_tolerance
        ):
            raise ValueError(
                "preflight_position_exit_tolerance must be greater than "
                "preflight_position_tolerance"
            )
        if (
            not math.isfinite(self.preflight_yaw_tolerance)
            or self.preflight_yaw_tolerance <= 0.0
            or self.preflight_yaw_tolerance > math.pi
        ):
            raise ValueError("preflight_yaw_tolerance must be in (0, pi]")
        numeric_guards = {
            "state_timeout_sec": self.state_timeout,
            "pose_timeout_sec": self.pose_timeout,
            "image_timeout_sec": self.image_timeout,
            "camera_info_timeout_sec": self.camera_info_timeout,
            "extended_state_timeout_sec": self.extended_state_timeout,
            "stamp_future_tolerance_sec": self.stamp_future_tolerance,
            "clock_timeout_sec": self.clock_timeout,
            "graph_timeout_sec": self.graph_timeout,
            "watchdog_timeout_sec": self.watchdog_timeout,
            "prearm_health_loss_grace_sec": self.prearm_health_loss_grace,
            "preflight_stable_sec": self.preflight_stable_duration,
            "preflight_position_tolerance": self.preflight_position_tolerance,
            "preflight_position_exit_tolerance": (
                self.preflight_position_exit_tolerance
            ),
            "prearm_velocity_timeout_sec": self.velocity_timeout,
            "prearm_velocity_stable_sec": self.prearm_velocity_stable_duration,
            "prearm_velocity_xy_tolerance_mps": self.prearm_velocity_xy_tolerance,
            "prearm_velocity_z_tolerance_mps": self.prearm_velocity_z_tolerance,
            "prearm_velocity_xy_exit_tolerance_mps": (
                self.prearm_velocity_xy_exit_tolerance
            ),
            "prearm_velocity_z_exit_tolerance_mps": (
                self.prearm_velocity_z_exit_tolerance
            ),
            "prearm_velocity_z_pose_corroborated_exit_tolerance_mps": (
                self.prearm_velocity_z_pose_corroborated_exit_tolerance
            ),
            "fleet_origin_clear_vertical_m": self.fleet_origin_clear_vertical_m,
        }
        invalid_guards = [
            name
            for name, value in numeric_guards.items()
            if not math.isfinite(value) or value <= 0.0
        ]
        if invalid_guards:
            raise ValueError("positive finite parameters required: " + ", ".join(invalid_guards))
        if (
            self.prearm_velocity_xy_exit_tolerance
            <= self.prearm_velocity_xy_tolerance
            or self.prearm_velocity_z_exit_tolerance
            <= self.prearm_velocity_z_tolerance
        ):
            raise ValueError(
                "prearm velocity exit tolerances must be greater than entry tolerances"
            )
        if not (
            self.prearm_velocity_z_exit_tolerance
            < self.prearm_velocity_z_pose_corroborated_exit_tolerance
            <= 0.20
        ):
            raise ValueError(
                "pose-corroborated vertical exit tolerance must be greater than "
                "the ordinary vertical exit tolerance and no more than 0.20 m/s"
            )
        if not 12.0 <= self.fleet_origin_clear_vertical_m <= min(
            TRANSIT_ALTITUDES_M.values()
        ):
            raise ValueError(
                "fleet_origin_clear_vertical_m must be within [12, lowest transit altitude]"
            )
        self.require_image = strict_bool_param("~require_image", True)
        self.require_camera_info = strict_bool_param("~require_camera_info", True)
        self.require_pipeline_health = strict_bool_param(
            "~require_pipeline_health", False
        )
        self.pipeline_health_timeout = float(
            rospy.get_param("~pipeline_health_timeout_sec", 2.5)
        )
        if (
            not math.isfinite(self.pipeline_health_timeout)
            or self.pipeline_health_timeout <= 0.0
        ):
            raise ValueError("pipeline_health_timeout_sec must be positive and finite")
        self.use_sim_time = strict_bool_param("/use_sim_time", False)
        self.max_target_step = float(rospy.get_param("~max_target_step", 60.0))
        if not math.isfinite(self.max_target_step) or self.max_target_step <= 0.0:
            raise ValueError("max_target_step must be positive and finite")
        self.follow_max_step_m = float(rospy.get_param("~follow_max_step_m", 300.0))
        if not math.isfinite(self.follow_max_step_m) or self.follow_max_step_m <= 0.0:
            raise ValueError("follow_max_step_m must be positive and finite")
        # Reactive-follow ownership follows the fixed fleet bands (UAV0 north,
        # UAV1 centre, UAV2 south) so exactly one aircraft shadows a mover.
        default_bands = {
            0: (300.0, 900.0),
            1: (-300.0, 300.0),
            2: (-900.0, -300.0),
        }
        band_min, band_max = default_bands.get(self.uav_id, (-300.0, 300.0))
        self.follow_band_min = float(rospy.get_param("~follow_band_min", band_min))
        self.follow_band_max = float(rospy.get_param("~follow_band_max", band_max))
        self.follow_optional_budget_sec = 0.0
        self.follow_min_budget_sec = float(rospy.get_param(
            "~follow_min_budget_sec", 10.0))
        self.follow_max_covariance_std_m = float(rospy.get_param(
            "~follow_max_covariance_std_m", 5.0))
        self.provisional_follow_duration_sec = float(rospy.get_param(
            "~provisional_follow_duration_sec", 8.0))
        self.provisional_follow_min_hits = int(rospy.get_param(
            "~provisional_follow_min_hits", 2))
        self.static_revisit_enabled = bool(rospy.get_param(
            "~static_revisit_enabled", True))
        self.static_revisit_duration_sec = float(rospy.get_param(
            "~static_revisit_duration_sec", 15.0))
        self.static_revisit_cooldown_sec = float(rospy.get_param(
            "~static_revisit_cooldown_sec", 600.0))
        self.static_revisit_last_dispatched = {}
        if (
            not math.isfinite(self.follow_min_budget_sec)
            or self.follow_min_budget_sec <= 0.0
            or not math.isfinite(self.follow_max_covariance_std_m)
            or self.follow_max_covariance_std_m <= 0.0
            or not math.isfinite(self.provisional_follow_duration_sec)
            or self.provisional_follow_duration_sec <= 0.0
            or isinstance(self.provisional_follow_min_hits, bool)
            or self.provisional_follow_min_hits < 2
            or not math.isfinite(self.static_revisit_duration_sec)
            or self.static_revisit_duration_sec <= 0.0
            or not math.isfinite(self.static_revisit_cooldown_sec)
            or self.static_revisit_cooldown_sec <= 0.0
        ):
            raise ValueError("follow budget and covariance limits must be positive")
        self.require_clean_git_for_control = strict_bool_param(
            "~require_clean_git_for_control", True
        )

        mission = dict(rospy.get_param("~mission", {}))
        waypoints_relative = mission.get("waypoints_relative", True)
        if type(waypoints_relative) is not bool:
            raise ValueError("mission.waypoints_relative must be a boolean")
        require_landing_clearance = mission.get("require_landing_clearance", False)
        if type(require_landing_clearance) is not bool:
            raise ValueError("mission.require_landing_clearance must be a boolean")
        self.params = MissionParameters(
            waypoints=waypoints_from_dicts(mission.get("waypoints", [])),
            waypoints_relative=waypoints_relative,
            prestream_duration=float(mission.get("prestream_duration", 2.0)),
            takeoff_altitude=float(mission.get("takeoff_altitude", 10.0)),
            return_altitude=float(mission.get("return_altitude", 10.0)),
            position_tolerance=float(mission.get("position_tolerance", 1.0)),
            fly_through_radius=float(mission.get("fly_through_radius", 0.0)),
            corner_fly_through_radius=float(mission.get(
                "corner_fly_through_radius", 0.0)),
            altitude_tolerance=float(mission.get("altitude_tolerance", 0.6)),
            yaw_tolerance=float(mission.get("yaw_tolerance", 0.35)),
            takeoff_hold=float(mission.get("takeoff_hold", 1.0)),
            return_hold=float(mission.get("return_hold", 1.0)),
            landed_hold=float(mission.get("landed_hold", 3.0)),
            landed_altitude_tolerance=float(mission.get("landed_altitude_tolerance", 0.35)),
            landing_rate=float(mission.get("landing_rate", 0.5)),
            command_retry_interval=float(mission.get("command_retry_interval", 1.0)),
            mode_timeout=float(mission.get("mode_timeout", 10.0)),
            arm_timeout=float(mission.get("arm_timeout", 10.0)),
            takeoff_timeout=float(mission.get("takeoff_timeout", 45.0)),
            waypoint_timeout=float(mission.get("waypoint_timeout", 90.0)),
            progress_timeout=float(mission.get("progress_timeout", 20.0)),
            progress_min_delta=float(mission.get("progress_min_delta", 0.5)),
            return_timeout=float(mission.get("return_timeout", 90.0)),
            landing_timeout=float(mission.get("landing_timeout", 90.0)),
            disarm_timeout=float(mission.get("disarm_timeout", 15.0)),
            failsafe_land_delay=float(mission.get("failsafe_land_delay", 5.0)),
            takeoff_radius=float(mission.get("takeoff_radius", 100.0)),
            max_mission_radius=float(mission.get("max_mission_radius", 80.0)),
            max_altitude=float(mission.get("max_altitude", 30.0)),
            geofence_margin=float(mission.get("geofence_margin", 5.0)),
            max_command_attempts=int(mission.get("max_command_attempts", 3)),
            require_landing_clearance=require_landing_clearance,
            follow_enabled=bool(mission.get("follow_enabled", False)),
            follow_altitude=float(mission.get("follow_altitude", 15.0)),
            follow_cruise_altitude=float(mission.get(
                "follow_cruise_altitude", 26.0)),
            follow_descend_after_sec=float(mission.get(
                "follow_descend_after_sec", 5.0)),
            follow_radius=float(mission.get("follow_radius", 8.0)),
            follow_max_sec=float(mission.get("follow_max_sec", 120.0)),
            follow_stale_sec=float(mission.get("follow_stale_sec", 5.0)),
            follow_hold=float(mission.get("follow_hold", 0.5)),
        )
        self.base_params = self.params
        self.controller = MissionController(self.params)

        enable_control = strict_bool_param("~enable_control", False)
        allow_arm = strict_bool_param("~allow_arm", False)
        token = str(rospy.get_param("~control_authorization", ""))
        expected_token = self.CONTROL_TOKENS.get(self.uav_id)
        exact_vehicle = self.vehicle_ns == f"/standard_vtol_{self.uav_id}"
        exact_command = self.command_ns == f"/xtdrone/standard_vtol_{self.uav_id}"
        self.control_authorized = (
            enable_control
            and allow_arm
            and expected_token is not None
            and token == expected_token
            and exact_vehicle
            and exact_command
        )
        requested_any_control = enable_control or allow_arm or bool(token)
        if requested_any_control and not self.control_authorized:
            rospy.logerr(
                "Real control was requested but the immutable three-part authorization failed; "
                "the node remains shadow-only"
            )

        self.fleet_store = FleetPlanStore()
        self.world_from_local: Optional[RigidTransform] = None
        self.fleet_return_phase = False
        enable_fleet_interface = strict_bool_param("~enable_fleet_interface", False)
        fleet_adapter_token = str(rospy.get_param("~fleet_adapter_authorization", ""))
        self.fleet_interface_authorized = fleet_adapter_is_authorized(
            self.uav_id,
            enable_fleet_interface,
            self.control_authorized,
            fleet_adapter_token,
        )
        if (enable_fleet_interface or fleet_adapter_token) and not self.fleet_interface_authorized:
            rospy.logerr(
                "Fleet adapter was requested but its independent authorization failed; "
                "no fleet services will be created"
            )

        self.state_msg: Optional[State] = None
        self.pose_msg: Optional[PoseStamped] = None
        self.velocity_msg: Optional[TwistStamped] = None
        self.extended_state_msg: Optional[ExtendedState] = None
        self.camera_info_msg: Optional[CameraInfo] = None
        self.last_state_mono: Optional[float] = None
        self.last_pose_mono: Optional[float] = None
        self.last_velocity_mono: Optional[float] = None
        self.last_image_mono: Optional[float] = None
        self.last_camera_info_mono: Optional[float] = None
        self.last_extended_mono: Optional[float] = None
        self.pipeline_ready = False
        self.pipeline_was_ready = False
        self.last_pipeline_ready_mono: Optional[float] = None
        self.last_pipeline_health_mono: Optional[float] = None
        self.pipeline_health_state = "DISABLED"
        self.pipeline_health_reason = "pipeline health gate is disabled"
        self.pipeline_health_mission_state = ""
        self.pipeline_health_contract_faulted = True
        self.state_stamp_guard = RosTimeStampGuard()
        self.pose_stamp_guard = RosTimeStampGuard()
        self.velocity_stamp_guard = RosTimeStampGuard()
        self.image_stamp_guard = RosTimeStampGuard()
        self.extended_stamp_guard = RosTimeStampGuard()
        self.started_armed_fault = False

        self.last_ros_time: Optional[float] = None
        self.last_clock_progress_mono = time.monotonic()
        self.clock_fault = False
        self.preflight_ready_since: Optional[float] = None
        self.preflight_anchor: Optional[PoseTarget] = None
        self.preflight_pose_stable_latched = False
        self.prearm_velocity_ready_since: Optional[float] = None
        self.prearm_velocity_stable_latched = False
        self.prearm_unhealthy_since: Optional[float] = None

        self.interface_ok = False
        self.interface_detail = "not checked"
        self.last_graph_success_mono: Optional[float] = None
        self.watchdog_ready = False
        self.watchdog_was_ready = False
        self.last_watchdog_ready_mono: Optional[float] = None
        self.watchdog_tripped = threading.Event()
        self.other_control_publishers: Dict[str, List[str]] = {}
        self.command_subscribers: Dict[str, List[str]] = {}

        self.last_actual_target: Optional[PoseTarget] = None
        self.last_actual_target_state: Optional[MissionState] = None
        self.arm_request_published = False
        self.last_status_publish = float("-inf")
        self.last_event_publish = float("-inf")
        self.last_recorded_state = self.controller.state.value
        self.last_loop_wall = None
        self.last_setpoint_wall = None
        self.terminal_summary_requested = False
        self.timing_fault = False
        # A service request may spend noticeable wall time hashing provenance
        # files before the mission starts.  Reserve the transition explicitly
        # so that work can happen without starving telemetry callbacks while
        # still rejecting concurrent start/route-mutation requests.
        self.start_in_progress = False
        self.start_reservation_epoch = 0
        self.active_start_reservation_epoch = None
        self.start_reservation_cancelled = False
        self.start_reservation_cancel_reason = ""
        self.start_reservation_plan_identity = None

        self.flight_recorder = None
        self.flight_run_dir = None
        self.flight_log_root = None
        if strict_bool_param("~enable_flight_recording", True):
            log_root = Path(str(rospy.get_param(
                "~flight_log_root",
                "/home/exusiai/Desktop/zhihang_team_ws/output/flight_qualification",
            ))).expanduser()
            run_id = "{}_uav{}_{}".format(
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                self.uav_id,
                os.getpid(),
            )
            self.flight_log_root = log_root
            self.flight_run_dir = log_root / run_id
            self.flight_recorder = FlightRecorder(
                self.flight_run_dir,
                run_id=run_id,
                capacity=int(rospy.get_param("~flight_record_queue_capacity", 2048)),
                fsync_interval_sec=float(rospy.get_param(
                    "~flight_record_fsync_interval_sec", 1.0)),
                interval_bin_width_ms=float(rospy.get_param(
                    "~flight_record_interval_bin_width_ms", 0.1)),
                interval_max_tracked_ms=float(rospy.get_param(
                    "~flight_record_interval_max_tracked_ms", 2000.0)),
                armed_warmup_sec=float(rospy.get_param(
                    "~flight_record_armed_warmup_sec", 3.0)),
                deferred_start=True,
            )
            if not self.flight_recorder.status().enabled:
                rospy.logerr(
                    "Flight recorder disabled itself: %s",
                    self.flight_recorder.status().last_error,
                )

        self.shadow_pose_pub = rospy.Publisher(
            self.team_ns + "/shadow_cmd_pose_enu", Pose, queue_size=1
        )
        self.state_pub = rospy.Publisher(
            self.team_ns + "/mission_state", String, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            self.team_ns + "/status", String, queue_size=1
        )

        self.actual_pose_pub = None
        self.actual_cmd_pub = None
        if self.control_authorized:
            self.actual_pose_pub = rospy.Publisher(
                self.command_ns + "/cmd_pose_enu", Pose, queue_size=1
            )
            self.actual_cmd_pub = rospy.Publisher(
                self.command_ns + "/cmd", String, queue_size=1
            )
            rospy.logwarn(
                "REAL CONTROL PUBLISHERS ENABLED for standard_vtol_%d; mission still requires "
                "a healthy preflight and an explicit start service call"
                , self.uav_id
            )
        else:
            rospy.loginfo("Shadow-only mode: no official control publishers were created")

        rospy.Subscriber(self.vehicle_ns + "/mavros/state", State, self._state_cb, queue_size=1)
        rospy.Subscriber(
            self.vehicle_ns + "/mavros/local_position/pose",
            PoseStamped,
            self._pose_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            self.vehicle_ns + "/mavros/local_position/velocity_local",
            TwistStamped,
            self._velocity_cb,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.vehicle_ns + "/mavros/extended_state",
            ExtendedState,
            self._extended_state_cb,
            queue_size=1,
        )
        if self.require_image:
            rospy.Subscriber(
                self.vehicle_ns + "/camera/image_raw", Image, self._image_cb, queue_size=1
            )
        else:
            rospy.loginfo(
                "Low-compute flight mode: full image deserialization is disabled in the "
                "mission controller"
            )
        rospy.Subscriber(
            self.vehicle_ns + "/camera/camera_info",
            CameraInfo,
            self._camera_info_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            self.team_ns + "/watchdog/ready",
            Bool,
            self._watchdog_ready_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            self.team_ns + "/watchdog/tripped",
            Bool,
            self._watchdog_tripped_cb,
            queue_size=1,
        )
        if self.require_pipeline_health:
            default_pipeline_ns = f"/team/perception/uav{self.uav_id}"
            pipeline_ready_topic = str(
                rospy.get_param(
                    "~pipeline_ready_topic", default_pipeline_ns + "/pipeline_ready"
                )
            )
            pipeline_health_topic = str(
                rospy.get_param(
                    "~pipeline_health_topic", default_pipeline_ns + "/pipeline_health"
                )
            )
            for name, topic in (
                ("pipeline_ready_topic", pipeline_ready_topic),
                ("pipeline_health_topic", pipeline_health_topic),
            ):
                if not topic.startswith("/") or topic.endswith("/"):
                    raise ValueError(f"{name} must be an absolute ROS topic")
            rospy.Subscriber(
                pipeline_ready_topic,
                Bool,
                self._pipeline_ready_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                pipeline_health_topic,
                PipelineHealth,
                self._pipeline_health_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
            rospy.loginfo(
                "Full perception-pipeline health is required: ready=%s health=%s",
                pipeline_ready_topic,
                pipeline_health_topic,
            )
        if self.params.follow_enabled:
            rospy.Subscriber(
                "/team/fleet/progress",
                FleetProgress,
                self._fleet_progress_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                "/team/fusion/dynamic_tracks",
                TargetTrackArray,
                self._dynamic_tracks_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                "/team/fusion/uav{}/dynamic_candidates".format(self.uav_id),
                TargetTrackArray,
                self._provisional_dynamic_cb,
                queue_size=1,
                tcp_nodelay=True,
            )
            if self.static_revisit_enabled:
                rospy.Subscriber(
                    "/team/fusion/static_revisit_candidates",
                    TargetTrackArray,
                    self._static_revisit_cb,
                    queue_size=1,
                    tcp_nodelay=True,
                )
            rospy.loginfo(
                "Reactive follow enabled: band y=[%.0f, %.0f] altitude=%.1f max=%.0fs",
                self.follow_band_min,
                self.follow_band_max,
                self.params.follow_altitude,
                self.params.follow_max_sec,
            )
        else:
            rospy.logwarn(
                "Perception pipeline health gate is disabled; this profile is for "
                "flight-only qualification, not an integrated search mission"
            )

        rospy.Service(self.team_ns + "/start", Trigger, self._start_service)
        rospy.Service(self.team_ns + "/return_home", Trigger, self._return_service)
        self.fleet_status_pub = None
        self.fleet_services = []
        if self.fleet_interface_authorized:
            fleet_ns = "/team/uav{}/fleet".format(self.uav_id)
            self.fleet_status_pub = rospy.Publisher(
                fleet_ns + "/status", FleetUavStatus, queue_size=1, latch=True
            )
            transform_topic = str(rospy.get_param(
                "~world_from_local_topic",
                "/team/localization/uav{}/world_from_local".format(self.uav_id),
            ))
            if not transform_topic.startswith("/"):
                raise ValueError("world_from_local_topic must be absolute")
            rospy.Subscriber(
                transform_topic, TransformStamped, self._world_from_local_cb,
                queue_size=1, tcp_nodelay=True,
            )
            self.fleet_services = [
                rospy.Service(fleet_ns + "/stage_plan", StagePlan, self._fleet_stage_service),
                rospy.Service(fleet_ns + "/commit_plan", CommitPlan, self._fleet_commit_service),
                rospy.Service(fleet_ns + "/release", Release, self._fleet_release_service),
                rospy.Service(fleet_ns + "/directive", Directive, self._fleet_directive_service),
            ]
            rospy.logwarn("AUTHORIZED fleet route adapter enabled for uav%d", self.uav_id)
        self.graph_thread = threading.Thread(
            target=self._graph_monitor_loop,
            name="single-uav-graph-monitor",
            daemon=True,
        )
        self.graph_thread.start()
        rospy.on_shutdown(self._shutdown)

    def _state_cb(self, msg: State) -> None:
        with self.lock:
            received_at = time.monotonic()
            first = self.state_msg is None
            self.state_msg = msg
            self.last_state_mono = received_at
            self.state_stamp_guard.observe(msg.header.stamp.to_sec(), received_at)
            if first and self.control_authorized and msg.armed:
                self.started_armed_fault = True
                rospy.logerr("Control node started while the vehicle was already armed; takeover is refused")

    def _fleet_progress_cb(self, msg: FleetProgress) -> None:
        with self.lock:
            value = float(msg.optional_task_budget_sec)
            self.follow_optional_budget_sec = (
                value if math.isfinite(value) and value > 0.0 else 0.0)

    def _dynamic_tracks_cb(self, msg: TargetTrackArray) -> None:
        """Shadow a confirmed dynamic mover inside this vehicle's y-band.

        The band rule makes followership unique across the three aircraft:
        whichever UAV owns the y-band containing the mover follows it.  The
        controller handles timeouts/staleness and returns to the route, so
        this callback only refreshes the injected target.
        """
        if not self.params.follow_enabled:
            return
        with self.lock:
            if self.controller.state not in (
                    MissionState.MISSION, MissionState.FOLLOWING):
                return
            if self.world_from_local is None:
                return
            now = rospy.Time.now().to_sec()
            target = None
            target_velocity = (0.0, 0.0)
            for track in msg.tracks:
                if int(track.class_id) not in (6, 7):
                    continue
                if int(track.state) not in (1, 2):
                    continue
                y = float(track.position_enu.y)
                owns_y = self.follow_band_min <= y <= self.follow_band_max
                if self.uav_id != 0 and y == self.follow_band_max:
                    owns_y = False
                if not owns_y:
                    continue
                required_hits = 30 if int(track.class_id) == 6 else 8
                if int(track.hit_count) < required_hits:
                    continue
                covariance = tuple(float(value) for value in track.covariance_xy)
                if (
                    len(covariance) != 4
                    or not all(math.isfinite(value) for value in covariance)
                    or math.sqrt(max(0.0, covariance[0] + covariance[3]))
                    > self.follow_max_covariance_std_m
                ):
                    continue
                velocity = getattr(track, "velocity_enu", None)
                yaw = 0.0
                if velocity is not None:
                    yaw = math.atan2(float(velocity.y), float(velocity.x))
                    target_velocity = (
                        float(velocity.x), float(velocity.y))
                local_target = self.world_from_local.world_to_local(MapPoint(
                    float(track.position_enu.x),
                    float(track.position_enu.y),
                    0.0,
                    yaw,
                ))
                target = PoseTarget(
                    local_target.x,
                    local_target.y,
                    local_target.z,
                    local_target.yaw,
                )
                break
            try:
                if target is not None and self.follow_optional_budget_sec \
                        >= self.follow_min_budget_sec:
                    self.controller.set_follow_target(
                        now,
                        target,
                        velocity_xy=target_velocity,
                        budget_sec=self.follow_optional_budget_sec,
                    )
                elif self.controller.state != MissionState.FOLLOWING:
                    self.controller.set_follow_target(now, None)
            except (TypeError, ValueError):
                pass

    def _provisional_dynamic_cb(self, msg: TargetTrackArray) -> None:
        """Give the observing aircraft one short chance to retain person_red.

        The fusion arbiter publishes a source-specific topic, so no y-band
        handoff or duplicate follower is possible here.  This private request
        cannot create a public track; normal motion/continuity gates remain the
        only path to the official result.
        """
        if not self.params.follow_enabled:
            return
        with self.lock:
            if self.controller.state not in (
                    MissionState.MISSION, MissionState.FOLLOWING):
                return
            if self.world_from_local is None:
                return
            if self.follow_optional_budget_sec < self.follow_min_budget_sec:
                return
            now = rospy.Time.now().to_sec()
            for track in msg.tracks:
                if int(track.class_id) != 7 or int(track.state) != 0:
                    continue
                if int(track.hit_count) < self.provisional_follow_min_hits:
                    continue
                covariance = tuple(float(value) for value in track.covariance_xy)
                if (
                    len(covariance) != 4
                    or not all(math.isfinite(value) for value in covariance)
                    or math.sqrt(max(0.0, covariance[0] + covariance[3]))
                    > self.follow_max_covariance_std_m
                ):
                    continue
                local_target = self.world_from_local.world_to_local(MapPoint(
                    float(track.position_enu.x),
                    float(track.position_enu.y),
                    0.0,
                    0.0,
                ))
                try:
                    self.controller.set_follow_target(
                        now,
                        PoseTarget(
                            local_target.x, local_target.y,
                            local_target.z, local_target.yaw),
                        velocity_xy=(0.0, 0.0),
                        budget_sec=min(
                            self.follow_optional_budget_sec,
                            self.provisional_follow_duration_sec),
                    )
                except (TypeError, ValueError):
                    continue
                rospy.loginfo_throttle(
                    2.0,
                    "uav%d retained source-owned person candidate for up to %.1fs",
                    self.uav_id, self.provisional_follow_duration_sec)
                break

    def _static_revisit_cb(self, msg: TargetTrackArray) -> None:
        """Spend only proven route surplus on one bounded static second look."""
        if not self.params.follow_enabled or not self.static_revisit_enabled:
            return
        with self.lock:
            if self.controller.state != MissionState.MISSION:
                return
            if self.world_from_local is None:
                return
            now = rospy.Time.now().to_sec()
            available = min(
                self.follow_optional_budget_sec,
                self.static_revisit_duration_sec,
            )
            if available < self.follow_min_budget_sec:
                return
            for track in msg.tracks:
                class_id = int(track.class_id)
                if class_id not in range(6):
                    continue
                y = float(track.position_enu.y)
                owns_y = self.follow_band_min <= y <= self.follow_band_max
                if self.uav_id != 0 and y == self.follow_band_max:
                    owns_y = False
                if not owns_y:
                    continue
                previous = self.static_revisit_last_dispatched.get(class_id)
                if previous is not None and now - previous < self.static_revisit_cooldown_sec:
                    continue
                covariance = tuple(float(value) for value in track.covariance_xy)
                if len(covariance) != 4 or not all(
                        math.isfinite(value) for value in covariance):
                    continue
                local_target = self.world_from_local.world_to_local(MapPoint(
                    float(track.position_enu.x),
                    float(track.position_enu.y),
                    0.0,
                    0.0,
                ))
                target = PoseTarget(
                    local_target.x,
                    local_target.y,
                    local_target.z,
                    local_target.yaw,
                )
                try:
                    self.controller.set_follow_target(
                        now, target, velocity_xy=(0.0, 0.0), budget_sec=available)
                except (TypeError, ValueError):
                    continue
                self.static_revisit_last_dispatched[class_id] = now
                rospy.loginfo(
                    "uav%d accepted bounded static revisit class=%d budget=%.1fs",
                    self.uav_id, class_id, available)
                break

    def _pose_cb(self, msg: PoseStamped) -> None:
        with self.lock:
            stamp = msg.header.stamp.to_sec()
            received_at = time.monotonic()
            self.pose_stamp_guard.observe(stamp, received_at)
            self.pose_msg = msg
            self.last_pose_mono = received_at

    def _velocity_cb(self, msg: TwistStamped) -> None:
        with self.lock:
            received_at = time.monotonic()
            previous_received_at = self.last_velocity_mono
            self.velocity_msg = msg
            self.last_velocity_mono = received_at
            self.velocity_stamp_guard.observe(msg.header.stamp.to_sec(), received_at)
            linear = msg.twist.linear
            finite = all(math.isfinite(value) for value in (linear.x, linear.y, linear.z))
            within_entry = (
                finite
                and math.hypot(linear.x, linear.y) <= self.prearm_velocity_xy_tolerance
                and abs(linear.z) <= self.prearm_velocity_z_tolerance
            )
            vertical_pose_corroborated, _corroboration_details = (
                self._vertical_velocity_exit_pose_corroborated(
                    received_at, msg.header.stamp.to_sec()
                )
            )
            within_exit = (
                finite
                and math.hypot(linear.x, linear.y)
                <= self.prearm_velocity_xy_exit_tolerance
                and (
                    abs(linear.z) <= self.prearm_velocity_z_exit_tolerance
                    or (
                        vertical_pose_corroborated
                        and abs(linear.z)
                        <= self.prearm_velocity_z_pose_corroborated_exit_tolerance
                    )
                )
            )
            sample_gap = (
                previous_received_at is None
                or received_at - previous_received_at > self.velocity_timeout
            )

            # A gap or malformed sample is a fail-closed break in continuity.
            # Once qualified, ordinary settling noise may use the wider exit
            # band, but any exit violation must start a new strict-entry dwell.
            if not finite or self.velocity_stamp_guard.fault:
                self.prearm_velocity_ready_since = None
                self.prearm_velocity_stable_latched = False
            elif sample_gap:
                self.prearm_velocity_stable_latched = False
                self.prearm_velocity_ready_since = received_at if within_entry else None
            elif self.prearm_velocity_stable_latched:
                if not within_exit:
                    self.prearm_velocity_ready_since = None
                    self.prearm_velocity_stable_latched = False
            elif within_entry:
                if self.prearm_velocity_ready_since is None:
                    self.prearm_velocity_ready_since = received_at
            else:
                self.prearm_velocity_ready_since = None

    def _extended_state_cb(self, msg: ExtendedState) -> None:
        with self.lock:
            received_at = time.monotonic()
            self.extended_state_msg = msg
            self.last_extended_mono = received_at
            self.extended_stamp_guard.observe(msg.header.stamp.to_sec(), received_at)

    def _image_cb(self, msg: Image) -> None:
        with self.lock:
            received_at = time.monotonic()
            self.last_image_mono = received_at
            self.image_stamp_guard.observe(msg.header.stamp.to_sec(), received_at)

    def _camera_info_cb(self, msg: CameraInfo) -> None:
        with self.lock:
            self.camera_info_msg = msg
            self.last_camera_info_mono = time.monotonic()

    def _watchdog_ready_cb(self, msg: Bool) -> None:
        with self.lock:
            if self.watchdog_was_ready and not msg.data:
                self.watchdog_tripped.set()
            self.watchdog_ready = bool(msg.data)
            self.watchdog_was_ready = self.watchdog_was_ready or self.watchdog_ready
            self.last_watchdog_ready_mono = time.monotonic()

    def _watchdog_tripped_cb(self, msg: Bool) -> None:
        if msg.data:
            self.watchdog_tripped.set()

    def _pipeline_ready_cb(self, msg: Bool) -> None:
        with self.lock:
            self.pipeline_ready = bool(msg.data)
            self.pipeline_was_ready = self.pipeline_was_ready or self.pipeline_ready
            self.last_pipeline_ready_mono = time.monotonic()

    def _pipeline_health_cb(self, msg: PipelineHealth) -> None:
        with self.lock:
            received_at = time.monotonic()
            self.pipeline_health_state = {
                PipelineHealth.STATE_READY: "READY",
                PipelineHealth.STATE_DEGRADED: "DEGRADED",
                PipelineHealth.STATE_LOST: "LOST",
            }.get(int(msg.state), "INVALID")
            self.pipeline_health_reason = str(msg.reason)
            self.last_pipeline_health_mono = received_at
            self.pipeline_health_mission_state = ""
            self.pipeline_health_contract_faulted = True
            try:
                reason = json.loads(self.pipeline_health_reason)
                reason_state = str(reason.get("state", "")).upper()
                mission_state = str(reason.get("mission_state", "")).upper()
                contract_valid = bool(
                    isinstance(reason, dict)
                    and reason_state == self.pipeline_health_state
                    and reason.get("mission_source") == "ready"
                    and type(reason.get("faulted")) is bool
                )
                if contract_valid:
                    self.pipeline_health_mission_state = mission_state
                    self.pipeline_health_contract_faulted = bool(reason["faulted"])
            except (AttributeError, TypeError, ValueError):
                pass

    def _world_from_local_cb(self, msg: TransformStamped) -> None:
        with self.lock:
            if self.fleet_store.staged is not None or self.controller.state != MissionState.WAIT_READY:
                return
            if str(msg.header.frame_id).lstrip("/") != "map":
                rospy.logerr_throttle(2.0, "fleet transform parent must be map")
                return
            expected_child = "uav{}_local_enu".format(self.uav_id)
            if str(msg.child_frame_id).lstrip("/") != expected_child:
                rospy.logerr_throttle(2.0, "fleet transform child identity mismatch")
                return
            value = msg.transform
            try:
                self.world_from_local = RigidTransform(
                    (
                        value.translation.x,
                        value.translation.y,
                        value.translation.z,
                    ),
                    (
                        value.rotation.x,
                        value.rotation.y,
                        value.rotation.z,
                        value.rotation.w,
                    ),
                )
            except ValueError as exc:
                rospy.logerr_throttle(2.0, "invalid fleet map transform: %s", exc)

    def _pipeline_ok(self, now: float) -> bool:
        if not self.require_pipeline_health:
            return True
        ready = (
            self.pipeline_ready
            and self._age(now, self.last_pipeline_ready_mono)
            <= self.pipeline_health_timeout
        )
        if ready:
            return True
        # ARM publication and the mission-state heartbeat travel over separate
        # ROS connections.  A dependency callback can therefore evaluate the
        # aggregator once against the preceding ARMING phase before it observes
        # ARM_ACK_HOLD and enables its configured in-flight grace.  Waive only
        # that explicit, fresh, previously-healthy phase-lag report.  As soon
        # as the aggregator reports ARM_ACK_HOLD + LOST, the core receives a
        # real failure and irreversibly enters FAILSAFE_LATCHED.
        controller = getattr(self, "controller", None)
        return bool(
            self.pipeline_was_ready
            and controller is not None
            and controller.state == MissionState.ARM_ACK_HOLD
            and self._age(now, self.last_pipeline_health_mono)
            <= self.pipeline_health_timeout
            and self.pipeline_health_mission_state == "ARMING"
            and self.pipeline_health_state in ("READY", "DEGRADED", "LOST")
            and not self.pipeline_health_contract_faulted
        )

    def _watchdog_ok(self, now: float) -> bool:
        return (
            self.watchdog_ready
            and not self.watchdog_tripped.is_set()
            and self._age(now, self.last_watchdog_ready_mono) <= self.watchdog_timeout
        )

    @staticmethod
    def _age(now: float, stamp: Optional[float]) -> float:
        return float("inf") if stamp is None else max(0.0, now - stamp)

    def _update_clock_guard(self, now_mono: float) -> bool:
        ros_now = rospy.Time.now().to_sec()
        if self.last_ros_time is None:
            self.last_ros_time = ros_now
            self.last_clock_progress_mono = now_mono
        elif ros_now < self.last_ros_time:
            self.clock_fault = True
        elif ros_now > self.last_ros_time:
            self.last_ros_time = ros_now
            self.last_clock_progress_mono = now_mono
        return (
            not self.clock_fault
            and ros_now > 0.0
            and now_mono - self.last_clock_progress_mono <= self.clock_timeout
        )

    def _refresh_graph(self) -> None:
        control_suffixes = (
            "/cmd_pose_flu",
            "/cmd_pose_enu",
            "/cmd_vel_flu",
            "/cmd_vel_enu",
            "/cmd_accel_flu",
            "/cmd_accel_enu",
            "/cmd",
        )
        control_topics = tuple(self.command_ns + suffix for suffix in control_suffixes)
        setpoint_topic = self.vehicle_ns + "/mavros/setpoint_raw/local"
        expected_bridge = f"/standard_vtol_{self.uav_id}_communication"
        try:
            publishers, subscribers, _services = rosgraph.Master(rospy.get_name()).getSystemState()
            publisher_map = {topic: nodes for topic, nodes in publishers}
            subscriber_map = {topic: nodes for topic, nodes in subscribers}
            own_name = rospy.get_name()
            command_subscribers = {
                topic: subscriber_map.get(topic, []) for topic in control_topics
            }
            other_control_publishers = {
                topic: [node for node in publisher_map.get(topic, []) if node != own_name]
                for topic in control_topics
            }
            setpoint_publishers = publisher_map.get(setpoint_topic, [])
            has_bridge = all(expected_bridge in command_subscribers[topic] for topic in control_topics)
            no_competitor = not any(other_control_publishers.values())
            setpoint_owner_ok = setpoint_publishers == [expected_bridge]
            interface_ok = has_bridge and no_competitor and setpoint_owner_ok
            detail_parts = []
            if not has_bridge:
                detail_parts.append("official XTDrone subscriber missing on one or more control inputs")
            if not no_competitor:
                detail_parts.append("competing XTDrone control publisher detected")
            if not setpoint_owner_ok:
                detail_parts.append("MAVROS raw-local setpoint publisher ownership is unexpected")
            with self.lock:
                self.command_subscribers = command_subscribers
                self.other_control_publishers = other_control_publishers
                self.interface_ok = interface_ok
                self.interface_detail = "ready" if interface_ok else "; ".join(detail_parts)
                self.last_graph_success_mono = time.monotonic()
        except Exception as exc:  # ROS master diagnostics must not crash the control loop.
            with self.lock:
                self.interface_ok = False
                self.interface_detail = f"ROS graph query failed: {exc}"

    def _graph_monitor_loop(self) -> None:
        while not rospy.is_shutdown():
            self._refresh_graph()
            time.sleep(1.0)

    def _best_effort_shutdown(self) -> None:
        """Ask PX4 to land on a clean mission-node shutdown.

        This cannot protect against SIGKILL or a deadlocked process; a separate
        watchdog is still required before declaring the controller flight-safe.
        """

        with self.lock:
            if (
                not self.control_authorized
                or self.actual_cmd_pub is None
                or self.state_msg is None
                or not self.state_msg.armed
                or self._age(time.monotonic(), self.last_state_mono) > self.state_timeout
                or self.controller.state
                in (MissionState.WAIT_READY, MissionState.COMPLETE, MissionState.ABORTED)
            ):
                return
            publisher = self.actual_cmd_pub
        for command in ("HOVER", "HOVER", "AUTO.LAND", "AUTO.LAND", "AUTO.LAND"):
            try:
                publisher.publish(String(data=command))
                time.sleep(0.05)
            except Exception:
                return

    def _shutdown(self) -> None:
        try:
            self._best_effort_shutdown()
        finally:
            recorder = self.flight_recorder
            if recorder is not None and not recorder.close(timeout=2.0):
                rospy.logerr("Flight recorder did not flush within the bounded shutdown window")

    def _pose_valid(self) -> bool:
        if self.pose_msg is None:
            return False
        pose = self.pose_msg.pose
        values = (
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        if not all(math.isfinite(value) for value in values):
            return False
        norm = math.sqrt(
            pose.orientation.x ** 2
            + pose.orientation.y ** 2
            + pose.orientation.z ** 2
            + pose.orientation.w ** 2
        )
        return 0.9 <= norm <= 1.1

    def _camera_info_valid(self, now: float) -> bool:
        if not self.require_camera_info:
            return True
        msg = self.camera_info_msg
        if (
            msg is None
            or self._age(now, self.last_camera_info_mono) > self.camera_info_timeout
            or msg.width <= 0
            or msg.height <= 0
            or len(msg.K) != 9
        ):
            return False
        return all(math.isfinite(value) for value in msg.K) and msg.K[0] > 0.0 and msg.K[4] > 0.0

    def _ground_motion_status(
        self, now: float, ros_now: Optional[float] = None
    ) -> Tuple[bool, Dict[str, object]]:
        """Return a fail-closed Schmitt pre-arm velocity gate and detail."""

        ros_now = rospy.Time.now().to_sec() if ros_now is None else ros_now
        msg = self.velocity_msg
        fresh = self._age(now, self.last_velocity_mono) <= self.velocity_timeout
        stamp_ok = self.velocity_stamp_guard.healthy(
            now,
            ros_now,
            self.velocity_timeout,
            self.velocity_timeout,
            self.stamp_future_tolerance,
        )
        speed_xy = None
        speed_z = None
        finite = False
        if msg is not None:
            linear = msg.twist.linear
            finite = all(math.isfinite(value) for value in (linear.x, linear.y, linear.z))
            if finite:
                speed_xy = math.hypot(linear.x, linear.y)
                speed_z = abs(linear.z)
        within_entry = bool(
            finite
            and speed_xy is not None
            and speed_z is not None
            and speed_xy <= self.prearm_velocity_xy_tolerance
            and speed_z <= self.prearm_velocity_z_tolerance
        )
        vertical_pose_corroborated, corroboration_details = (
            self._vertical_velocity_exit_pose_corroborated(now, ros_now)
        )
        within_exit = bool(
            finite
            and speed_xy is not None
            and speed_z is not None
            and speed_xy <= self.prearm_velocity_xy_exit_tolerance
            and (
                speed_z <= self.prearm_velocity_z_exit_tolerance
                or (
                    vertical_pose_corroborated
                    and speed_z
                    <= self.prearm_velocity_z_pose_corroborated_exit_tolerance
                )
            )
        )

        if not (fresh and stamp_ok and finite):
            # Metadata/data-integrity failures are not Schmitt noise.  Clear
            # the latch so recovery must prove the strict entry band again.
            self.prearm_velocity_ready_since = None
            self.prearm_velocity_stable_latched = False
        elif self.prearm_velocity_stable_latched:
            if not within_exit:
                self.prearm_velocity_ready_since = None
                self.prearm_velocity_stable_latched = False
        elif not within_entry:
            self.prearm_velocity_ready_since = None
        else:
            if self.prearm_velocity_ready_since is None:
                self.prearm_velocity_ready_since = now
            if (
                now - self.prearm_velocity_ready_since
                >= self.prearm_velocity_stable_duration
            ):
                self.prearm_velocity_stable_latched = True

        stable_for = (
            0.0
            if self.prearm_velocity_ready_since is None
            else max(0.0, now - self.prearm_velocity_ready_since)
        )
        stable = bool(
            fresh
            and stamp_ok
            and finite
            and self.prearm_velocity_stable_latched
        )
        if msg is None:
            gate_state = "MISSING"
        elif not fresh:
            gate_state = "STALE"
        elif not stamp_ok:
            gate_state = "STAMP_INVALID"
        elif not finite:
            gate_state = "NONFINITE"
        elif self.prearm_velocity_stable_latched:
            gate_state = "LATCHED"
        elif within_entry:
            gate_state = "QUALIFYING_ENTRY"
        elif within_exit:
            gate_state = "STRICT_REENTRY_REQUIRED"
        else:
            gate_state = "EXIT_THRESHOLD_EXCEEDED"

        active_band = "exit" if self.prearm_velocity_stable_latched else "entry"
        active_xy_tolerance = (
            self.prearm_velocity_xy_exit_tolerance
            if self.prearm_velocity_stable_latched
            else self.prearm_velocity_xy_tolerance
        )
        active_z_tolerance = (
            (
                self.prearm_velocity_z_pose_corroborated_exit_tolerance
                if vertical_pose_corroborated
                else self.prearm_velocity_z_exit_tolerance
            )
            if self.prearm_velocity_stable_latched
            else self.prearm_velocity_z_tolerance
        )
        details = {
            "velocity_fresh": fresh,
            "velocity_stamp_ok": stamp_ok,
            "velocity_valid": finite,
            "ground_speed_xy_mps": speed_xy,
            "ground_speed_z_abs_mps": speed_z,
            "ground_motion_stable": stable,
            "ground_motion_gate_state": gate_state,
            "ground_motion_stable_latched": self.prearm_velocity_stable_latched,
            "ground_motion_stable_sec": stable_for,
            "ground_motion_stable_required_sec": self.prearm_velocity_stable_duration,
            "ground_motion_within_entry_threshold": within_entry,
            "ground_motion_within_exit_threshold": within_exit,
            "ground_motion_active_threshold_band": active_band,
            "ground_motion_active_xy_tolerance_mps": active_xy_tolerance,
            "ground_motion_active_z_tolerance_mps": active_z_tolerance,
            "ground_motion_entry_xy_tolerance_mps": (
                self.prearm_velocity_xy_tolerance
            ),
            "ground_motion_entry_z_tolerance_mps": (
                self.prearm_velocity_z_tolerance
            ),
            "ground_motion_exit_xy_tolerance_mps": (
                self.prearm_velocity_xy_exit_tolerance
            ),
            "ground_motion_exit_z_tolerance_mps": (
                self.prearm_velocity_z_exit_tolerance
            ),
            "ground_motion_pose_corroborated_z_exit_tolerance_mps": (
                self.prearm_velocity_z_pose_corroborated_exit_tolerance
            ),
            "ground_motion_vertical_pose_corroborated": (
                vertical_pose_corroborated
            ),
            "velocity_last_stamp": self.velocity_stamp_guard.last_stamp,
            "velocity_stamp_fault": self.velocity_stamp_guard.fault,
        }
        details.update(corroboration_details)
        return stable, details

    def _vertical_velocity_exit_pose_corroborated(
        self, now: float, ros_now: float
    ) -> Tuple[bool, Dict[str, object]]:
        """Corroborate bounded vertical estimator motion with physical pose.

        This path is exit-only: it cannot establish the initial velocity latch.
        It remains available only while the independent pose Schmitt gate was
        already latched, the vehicle is freshly reported on ground, and the
        current 3-D pose/yaw remain inside that gate's exit envelope.
        """

        current = self._current_pose()
        anchor = self.preflight_anchor
        position_drift = None
        yaw_drift = None
        landed = self._landed(now, ros_now)
        if current is not None and anchor is not None:
            position_drift = math.sqrt(
                (current.x - anchor.x) ** 2
                + (current.y - anchor.y) ** 2
                + (current.z - anchor.z) ** 2
            )
            yaw_drift = abs(
                math.atan2(
                    math.sin(current.yaw - anchor.yaw),
                    math.cos(current.yaw - anchor.yaw),
                )
            )
        corroborated = bool(
            self.preflight_pose_stable_latched
            and landed is True
            and position_drift is not None
            and yaw_drift is not None
            and position_drift <= self.preflight_position_exit_tolerance
            and yaw_drift <= self.preflight_yaw_tolerance
        )
        return corroborated, {
            "ground_motion_corroboration_landed": landed,
            "ground_motion_corroboration_position_drift_m": position_drift,
            "ground_motion_corroboration_yaw_drift_rad": yaw_drift,
        }

    def _landed(
        self,
        now: Optional[float] = None,
        ros_now: Optional[float] = None,
    ) -> Optional[bool]:
        now = time.monotonic() if now is None else now
        ros_now = rospy.Time.now().to_sec() if ros_now is None else ros_now
        if (
            self.extended_state_msg is None
            or self._age(now, self.last_extended_mono) > self.extended_state_timeout
            or not self.extended_stamp_guard.healthy(
                now,
                ros_now,
                self.extended_state_timeout,
                self.extended_state_timeout,
                self.stamp_future_tolerance,
            )
        ):
            return None
        return self.extended_state_msg.landed_state == ExtendedState.LANDED_STATE_ON_GROUND

    def _health(
        self, now: float, clock_ok: bool
    ) -> Tuple[bool, bool, bool, Dict[str, object]]:
        ros_now = rospy.Time.now().to_sec()
        ground_motion_stable, motion_details = self._ground_motion_status(now, ros_now)
        state_fresh = self._age(now, self.last_state_mono) <= self.state_timeout
        pose_fresh = self._age(now, self.last_pose_mono) <= self.pose_timeout
        image_fresh = (
            not self.require_image or self._age(now, self.last_image_mono) <= self.image_timeout
        )
        image_stamp_ok = (
            not self.require_image
            or self.image_stamp_guard.healthy(
                now,
                ros_now,
                self.image_timeout,
                self.image_timeout,
                self.stamp_future_tolerance,
            )
        )
        extended_fresh = (
            self._age(now, self.last_extended_mono) <= self.extended_state_timeout
        )
        extended_stamp_ok = self.extended_stamp_guard.healthy(
            now,
            ros_now,
            self.extended_state_timeout,
            self.extended_state_timeout,
            self.stamp_future_tolerance,
        )
        connected = self.state_msg is not None and bool(self.state_msg.connected)
        state_stamp_ok = self.state_stamp_guard.healthy(
            now,
            ros_now,
            self.state_timeout,
            self.state_timeout,
            self.stamp_future_tolerance,
        )
        pose_stamp_ok = self.pose_stamp_guard.healthy(
            now,
            ros_now,
            self.pose_timeout,
            self.pose_timeout,
            self.stamp_future_tolerance,
        )
        critical = (
            state_fresh
            and state_stamp_ok
            and pose_fresh
            and pose_stamp_ok
            and connected
            and self._pose_valid()
            and clock_ok
        )
        graph_fresh = self._age(now, self.last_graph_success_mono) <= self.graph_timeout
        watchdog_ok = self._watchdog_ok(now)
        if self.control_authorized:
            critical = (
                critical
                and self.use_sim_time
                and graph_fresh
                and self.interface_ok
                and watchdog_ok
                and not self.started_armed_fault
            )
        pipeline_ok = self._pipeline_ok(now)
        perception = (
            image_fresh
            and image_stamp_ok
            and self._camera_info_valid(now)
            and pipeline_ok
        )
        details = {
            "state_fresh": state_fresh,
            "state_stamp_ok": state_stamp_ok,
            "pose_fresh": pose_fresh,
            "image_fresh": image_fresh,
            "image_stamp_ok": image_stamp_ok,
            "extended_fresh": extended_fresh,
            "extended_stamp_ok": extended_stamp_ok,
            "connected": connected,
            "pose_valid": self._pose_valid(),
            "pose_stamp_ok": pose_stamp_ok,
            "ros_time": ros_now,
            "stamp_future_tolerance_sec": self.stamp_future_tolerance,
            "state_last_stamp": self.state_stamp_guard.last_stamp,
            "state_stamp_fault": self.state_stamp_guard.fault,
            "pose_last_stamp": self.pose_stamp_guard.last_stamp,
            "pose_stamp_fault": self.pose_stamp_guard.fault,
            "clock_ok": clock_ok,
            "use_sim_time": self.use_sim_time,
            "interface_ok": self.interface_ok,
            "interface_fresh": graph_fresh,
            "watchdog_ok": watchdog_ok,
            "watchdog_tripped": self.watchdog_tripped.is_set(),
            "camera_info_valid": self._camera_info_valid(now),
            "pipeline_health_required": self.require_pipeline_health,
            "pipeline_health_ok": pipeline_ok,
            "pipeline_health_age_sec": (
                None
                if self.last_pipeline_ready_mono is None
                else self._age(now, self.last_pipeline_ready_mono)
            ),
            "pipeline_health_state": self.pipeline_health_state,
            "pipeline_health_reason": self.pipeline_health_reason,
            "started_armed_fault": self.started_armed_fault,
            "arm_transaction_pending": self.controller.arm_transaction_pending,
            "arm_transaction_acknowledged": (
                self.controller.arm_transaction_acknowledged
            ),
        }
        details.update(motion_details)
        preflight = (
            critical
            and perception
            and extended_fresh
            and extended_stamp_ok
            and self._landed(now, ros_now) is True
            and ground_motion_stable
        )
        return critical, preflight, perception, details

    def _prearm_health_hold(
        self,
        now: float,
        critical: bool,
        perception: bool,
        details: Dict[str, object],
    ) -> bool:
        """Freeze, but never advance, through a brief pre-arm health gap.

        This is deliberately limited to PRESTREAM/SET_OFFBOARD while the cached
        vehicle state is connected and disarmed.  A real disconnect, invalid
        pose, watchdog/interface failure, ARMING, or any airborne state bypasses
        the grace period and retains the existing fail-closed behavior.  A
        transient perception-pipeline heartbeat gap receives the same bounded
        hold: no OFFBOARD/ARM command is emitted while perception is unhealthy,
        and a gap that outlives the grace period still aborts fail-closed.
        """

        if critical and perception:
            self.prearm_unhealthy_since = None
            details["prearm_health_hold"] = False
            return False

        eligible_state = self.controller.state in (
            MissionState.PRESTREAM,
            MissionState.SET_OFFBOARD,
        )
        hard_guards_ok = (
            self.state_msg is not None
            and bool(self.state_msg.connected)
            and not bool(self.state_msg.armed)
            and bool(details.get("pose_valid", False))
            and bool(details.get("use_sim_time", False))
            and bool(details.get("interface_ok", False))
            and bool(details.get("watchdog_ok", False))
            and not bool(details.get("watchdog_tripped", True))
            and not bool(details.get("started_armed_fault", True))
        )
        if not eligible_state or not hard_guards_ok:
            self.prearm_unhealthy_since = None
            details["prearm_health_hold"] = False
            return False

        if self.prearm_unhealthy_since is None:
            self.prearm_unhealthy_since = now
        elapsed = max(0.0, now - self.prearm_unhealthy_since)
        hold = elapsed < self.prearm_health_loss_grace
        details["prearm_health_hold"] = hold
        details["prearm_health_hold_reason"] = (
            "critical_and_perception"
            if not critical and not perception
            else "critical"
            if not critical
            else "perception"
        )
        details["prearm_health_hold_elapsed_sec"] = elapsed
        details["prearm_health_hold_remaining_sec"] = max(
            0.0, self.prearm_health_loss_grace - elapsed
        )
        return hold

    def _critical_failure_reason(self, details: Dict[str, object]) -> str:
        checks = [
            "state_fresh",
            "state_stamp_ok",
            "pose_fresh",
            "pose_stamp_ok",
            "connected",
            "pose_valid",
            "clock_ok",
        ]
        if self.control_authorized:
            checks.extend(
                ("use_sim_time", "interface_fresh", "interface_ok", "watchdog_ok")
            )
        failed = [name for name in checks if not bool(details.get(name, False))]
        if bool(details.get("started_armed_fault", False)):
            failed.append("started_armed_fault")
        if bool(details.get("watchdog_tripped", False)):
            failed.append("watchdog_tripped")
        return (
            "critical health failed: " + ", ".join(dict.fromkeys(failed))
            if failed
            else "critical state or pose telemetry became unavailable"
        )

    def _current_pose(self) -> Optional[PoseTarget]:
        if self.pose_msg is None:
            return None
        pose = self.pose_msg.pose
        q = pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        return PoseTarget(pose.position.x, pose.position.y, pose.position.z, yaw)

    @staticmethod
    def _to_pose_msg(target: PoseTarget) -> Pose:
        msg = Pose()
        msg.position.x = target.x
        msg.position.y = target.y
        msg.position.z = target.z
        msg.orientation.z = math.sin(target.yaw * 0.5)
        msg.orientation.w = math.cos(target.yaw * 0.5)
        return msg

    def _target_safe(self, target: PoseTarget) -> bool:
        return self._target_rejection_reason(target) is None

    def _target_rejection_reason(self, target: PoseTarget) -> Optional[str]:
        """Return a precise sanitizer failure, independent of watchdog state."""
        if self.controller.home is None:
            return "home unavailable"
        if not all(math.isfinite(value) for value in (target.x, target.y, target.z, target.yaw)):
            return "non-finite coordinate"
        home = self.controller.home
        if math.hypot(target.x - home.x, target.y - home.y) > self.params.max_mission_radius:
            return "outside mission radius"
        relative_z = target.z - home.z
        if relative_z < -0.2 or relative_z > self.params.max_altitude:
            return "outside altitude limits"
        if self.last_actual_target is not None:
            jump = math.sqrt(
                (target.x - self.last_actual_target.x) ** 2
                + (target.y - self.last_actual_target.y) ** 2
                + (target.z - self.last_actual_target.z) ** 2
            )
            step_limit = (
                self.follow_max_step_m
                if (
                    self.controller.state == MissionState.FOLLOWING
                    or self.last_actual_target_state == MissionState.FOLLOWING
                )
                else self.max_target_step
            )
            # A fleet RETURN corridor deliberately starts at the freshly
            # observed aircraft pose.  The previous route setpoint may still
            # be tens of metres ahead of the aircraft at the instant the
            # directive arrives; comparing that stale *command* with a hold at
            # the actual pose produced a false 69.7 m sanitizer trip.  This is
            # the one safe state handoff exception: only corridor point zero,
            # and only when it coincides with current telemetry.  Subsequent
            # corridor points remain subject to the normal 60 m bound.
            current_pose = self._current_pose()
            handoff_distance = None
            if current_pose is not None:
                handoff_distance = math.sqrt(
                    (target.x - current_pose.x) ** 2
                    + (target.y - current_pose.y) ** 2
                    + (target.z - current_pose.z) ** 2
                )
            return_handoff_to_observed_pose = (
                self.controller.state == MissionState.RETURN_TO_HOLD
                and self.controller.fleet_return_index == 0
                and handoff_distance is not None
                and handoff_distance <= 1.0
            )
            # A fleet HOLD is a direct handoff to the observed pose as well.
            # Without this, the first HOLDING setpoint can be compared with a
            # stale route target tens of metres away and falsely rejected
            # (uav2 failed with a 69.72 m step in the 20260814 run).
            holding_handoff_to_observed_pose = (
                self.controller.state == MissionState.HOLDING
                and handoff_distance is not None
                and handoff_distance <= 1.0
            )
            if (
                jump > step_limit
                and not return_handoff_to_observed_pose
                and not holding_handoff_to_observed_pose
            ):
                return "target step {:.2f} m exceeds {:.2f} m".format(
                    jump, step_limit
                )
        return None

    def _command_safe(
        self,
        command: str,
        critical_ok: bool,
        perception_ok: bool,
    ) -> bool:
        if (
            not self.control_authorized
            or self.state_msg is None
            or self.watchdog_tripped.is_set()
        ):
            return False
        state = self.controller.state
        watchdog_ok = self._watchdog_ok(time.monotonic())
        if command == "ARM":
            return (
                state == MissionState.ARMING
                and watchdog_ok
                and critical_ok
                and perception_ok
                and self.state_msg.connected
                and not self.state_msg.armed
                and self.state_msg.mode.upper() == "OFFBOARD"
                and self._landed() is True
            )
        if command == "DISARM":
            pose = self._current_pose()
            return (
                state == MissionState.DISARMING
                and watchdog_ok
                and critical_ok
                and self.state_msg.connected
                and self.state_msg.armed
                and pose is not None
                and self._landed() is True
                and self.controller.home is not None
                and math.hypot(
                    pose.x - self.controller.home.x,
                    pose.y - self.controller.home.y,
                ) <= self.params.position_tolerance
                and pose.z <= self.controller.home.z + self.params.landed_altitude_tolerance
            )
        if command == "HOVER":
            if state == MissionState.FAILSAFE_LATCHED:
                return True
            return (
                state == MissionState.PRESTREAM
                and watchdog_ok
                and critical_ok
                and perception_ok
                and self.state_msg.connected
                and not self.state_msg.armed
                and self._landed() is True
            )
        if command == "OFFBOARD":
            return (
                state == MissionState.SET_OFFBOARD
                and watchdog_ok
                and critical_ok
                and perception_ok
                and self.state_msg.connected
                and not self.state_msg.armed
                and self._landed() is True
            )
        if command == "AUTO.LOITER":
            return state == MissionState.FAILSAFE_LATCHED
        if command == "AUTO.LAND":
            if state == MissionState.EMERGENCY_LAND:
                return True
            pose = self._current_pose()
            return (
                state == MissionState.LANDED_WAIT
                and watchdog_ok
                and critical_ok
                and self.state_msg.connected
                and self.state_msg.armed
                and pose is not None
                and self.controller.home is not None
                and math.hypot(
                    pose.x - self.controller.home.x,
                    pose.y - self.controller.home.y,
                ) <= self.params.position_tolerance
                and pose.z <= self.controller.home.z + self.params.landed_altitude_tolerance
            )
        return False

    def _command_disposition(
        self,
        command: str,
        critical_ok: bool,
        perception_ok: bool,
    ) -> str:
        """Return publish, suppress, or reject for a generated command.

        ARM is transported over a reliable local ROS connection.  Once the
        first guarded request has been published, retries are suppressed while
        waiting for the low-rate MAVROS State acknowledgement.  This prevents
        a normal ON_GROUND -> IN_AIR transition from turning a duplicate ARM
        retry into a false actuator-guard abort.
        """

        if command == "ARM" and self.arm_request_published:
            return "suppress"
        if self._command_safe(command, critical_ok, perception_ok):
            return "publish"
        return "reject"

    def _commit_arm_publication(self, mission_now: float, pose: PoseTarget, output):
        """Latch the actuator-boundary crossing immediately after ROS publish.

        Publication is a one-way transaction: even if the following MAVROS
        State samples still say ``armed=false``, another ARM must never be
        emitted and an ordinary grounded abort is no longer safe.
        """

        self.arm_request_published = True
        try:
            self.controller.note_arm_request_published(mission_now)
        except (RuntimeError, ValueError) as exc:
            self.controller.latch_failsafe(
                mission_now,
                pose,
                "ARM publication transaction could not be committed: {}".format(exc),
            )
            return replace(
                output,
                state=self.controller.state,
                command=None,
                reason=self.controller.reason,
            )
        # The core is already safely pending, while this cycle's public output
        # preserves the ARMING intent.  ARM_ACK_HOLD is guaranteed by the core
        # to survive at least one subsequent update, so both states are
        # observable without delaying the transaction latch.
        return output

    def _fleet_grounded_ready(self) -> Tuple[bool, str]:
        if not self.fleet_interface_authorized:
            return False, "fleet route adapter is not authorized"
        if getattr(self, "start_in_progress", False):
            return False, "mission start is already in progress"
        if self.controller.state != MissionState.WAIT_READY:
            return False, "fleet plan changes require WAIT_READY"
        if self.state_msg is None or self.state_msg.armed:
            return False, "fresh disarmed state is required"
        if self._landed() is not True:
            return False, "fresh ON_GROUND state is required"
        if self.world_from_local is None:
            return False, "world_from_local transform is not ready"
        if self._current_pose() is None:
            return False, "local home pose is unavailable"
        return True, "ready"

    def _build_fleet_return_path(self, pose: PoseTarget):
        if self.world_from_local is None or self.controller.home is None:
            raise RuntimeError("map transform/home is unavailable for fleet return")
        committed = self.fleet_store.committed
        if committed is None or not committed.waypoints:
            raise RuntimeError(
                "committed audited plan endpoint is unavailable for fleet return"
            )
        home = self.controller.home
        audited_hold = committed.waypoints[-1]
        return build_local_return_corridor(
            self.uav_id,
            self.world_from_local,
            MapPoint(pose.x, pose.y, pose.z, pose.yaw),
            MapPoint(home.x, home.y, home.z, home.yaw),
            MapPoint(
                audited_hold.x,
                audited_hold.y,
                audited_hold.z,
                audited_hold.yaw,
            ),
        )

    def _fleet_stage_service(self, request) -> StagePlanResponse:
        with self.lock:
            ready, reason = self._fleet_grounded_ready()
            if not ready:
                return StagePlanResponse(False, reason, "")
            if int(request.uav_index) != self.uav_id:
                return StagePlanResponse(False, "stage request UAV identity mismatch", "")
            try:
                segments = []
                for source in request.segments:
                    if source.plan_id != request.plan_id or source.plan_hash != request.plan_hash:
                        raise ValueError("request and segment plan identities disagree")
                    segments.append(MapSegment(
                        plan_id=str(source.plan_id),
                        plan_hash=str(source.plan_hash),
                        uav_index=int(source.uav_index),
                        lane_id=int(source.lane_id),
                        segment_id=int(source.segment_id),
                        generation=int(source.generation),
                        frame_id=str(source.header.frame_id),
                        transit_altitude_m=float(source.transit_altitude_m),
                        estimated_length_m=float(source.estimated_length_m),
                        points=tuple(MapPoint(
                            float(point.x), float(point.y), float(point.z), float(point.yaw)
                        ) for point in source.points),
                    ))
                pose = self._current_pose()
                assert pose is not None and self.world_from_local is not None
                plan = build_local_fleet_plan(
                    self.uav_id,
                    tuple(segments),
                    self.world_from_local,
                    MapPoint(pose.x, pose.y, pose.z, pose.yaw),
                )
                self.fleet_store.stage(plan)
                self.fleet_return_phase = False
                return StagePlanResponse(True, "audited map route staged", plan.plan_hash)
            except (TypeError, ValueError, RuntimeError) as exc:
                return StagePlanResponse(False, str(exc), "")

    def _fleet_commit_service(self, request) -> CommitPlanResponse:
        with self.lock:
            ready, reason = self._fleet_grounded_ready()
            if not ready:
                return CommitPlanResponse(False, reason, "")
            if int(request.uav_index) != self.uav_id:
                return CommitPlanResponse(False, "commit request UAV identity mismatch", "")
            try:
                plan = self.fleet_store.commit(str(request.plan_id), str(request.plan_hash))
                altitude = TRANSIT_ALTITUDES_M[self.uav_id]
                self.params = replace(
                    self.base_params,
                    waypoints=plan.waypoints,
                    waypoints_relative=False,
                    takeoff_altitude=altitude,
                    return_altitude=altitude,
                    max_mission_radius=2200.0,
                    max_altitude=45.0,
                    waypoint_timeout=FLEET_WAYPOINT_TIMEOUT_SEC,
                    progress_timeout=FLEET_PROGRESS_TIMEOUT_SEC,
                    return_timeout=FLEET_RETURN_TIMEOUT_SEC,
                    require_landing_clearance=True,
                )
                self.controller = MissionController(self.params)
                self.last_recorded_state = self.controller.state.value
                return CommitPlanResponse(True, "staged route committed", plan.plan_hash)
            except (TypeError, ValueError, RuntimeError) as exc:
                return CommitPlanResponse(False, str(exc), "")

    def _fleet_release_service(self, request) -> ReleaseResponse:
        identity = (
            str(request.plan_id),
            str(request.plan_hash),
            int(request.generation),
        )
        with self.lock:
            ready, reason = self._fleet_grounded_ready()
            if not ready:
                return ReleaseResponse(False, reason)
            if int(request.uav_index) != self.uav_id:
                return ReleaseResponse(False, "release request UAV identity mismatch")
            try:
                self.fleet_store.validate_release(*identity)
            except (TypeError, ValueError, RuntimeError) as exc:
                return ReleaseResponse(False, str(exc))
            reservation_error = self._reserve_start_locked(identity)
            if reservation_error:
                return ReleaseResponse(False, reservation_error)
            reservation_epoch = self.active_start_reservation_epoch

        response = self._complete_start_reservation(reservation_epoch, identity)
        return ReleaseResponse(bool(response.success), str(response.message))

    def _fleet_directive_service(self, request) -> DirectiveResponse:
        with self.lock:
            if not self.fleet_interface_authorized or int(request.uav_index) != self.uav_id:
                return DirectiveResponse(False, "fleet directive authorization/identity failed")
            plan = self.fleet_store.committed or self.fleet_store.staged
            directive = int(request.directive)
            if plan is None and directive not in (
                DirectiveRequest.CANCEL_GROUNDED,
                DirectiveRequest.RETURN,
            ):
                return DirectiveResponse(False, "no fleet plan is staged")
            if plan is not None and (
                plan.plan_id != request.plan_id or plan.plan_hash != request.plan_hash
            ):
                return DirectiveResponse(False, "directive plan identity mismatch")
            if directive in (
                DirectiveRequest.CANCEL_GROUNDED,
                DirectiveRequest.RETURN,
            ) and (
                getattr(self, "start_in_progress", False)
                and self.controller.state == MissionState.WAIT_READY
                and not self.fleet_store.released
            ):
                # A rospy client timeout cannot cancel the server callback that
                # is building evidence.  Invalidate the reservation here; the
                # late callback must observe this epoch before controller.begin
                # and turn the committed plan into an explicit ABORTED state.
                # Once controller.begin/mark_released has crossed this locked
                # boundary, merely latching the epoch is too late: RETURN must
                # fall through to the live-state handling below and abort or
                # recover the already-started mission.
                self.start_reservation_cancelled = True
                self.start_reservation_cancel_reason = (
                    str(request.reason)
                    or "fleet cancelled an unresolved release transaction"
                )
                if directive == DirectiveRequest.RETURN:
                    self.fleet_return_phase = True
                return DirectiveResponse(
                    True,
                    "mission-start cancellation latched; late release cannot begin",
                )
            now = rospy.Time.now().to_sec()
            pose = self._current_pose()
            if directive == DirectiveRequest.CANCEL_GROUNDED:
                ready, reason = self._fleet_grounded_ready()
                if not ready:
                    return DirectiveResponse(False, reason)
                try:
                    self.fleet_store.cancel_grounded()
                    self.params = self.base_params
                    self.controller = MissionController(self.params)
                    self.last_recorded_state = self.controller.state.value
                    return DirectiveResponse(True, "grounded fleet plan cancelled")
                except RuntimeError as exc:
                    return DirectiveResponse(False, str(exc))
            if pose is None or self.state_msg is None:
                return DirectiveResponse(False, "fresh pose and state are required")
            if directive == DirectiveRequest.HOLD:
                if self.controller.state == MissionState.HOLDING:
                    return DirectiveResponse(True, "hold is already active")
                accepted = self.controller.request_hold(now, pose)
                return DirectiveResponse(accepted, "hold accepted" if accepted else "hold not allowed")
            if directive == DirectiveRequest.RESUME:
                if self.controller.state in (
                    MissionState.MISSION,
                    MissionState.RETURN_TO_HOLD,
                    MissionState.WAIT_LAND_CLEARANCE,
                    MissionState.RETURNING,
                ) and self.controller.hold_resume_state is None:
                    return DirectiveResponse(True, "hold is already resumed")
                accepted = self.controller.resume(now)
                return DirectiveResponse(accepted, "resume accepted" if accepted else "resume not allowed")
            if directive == DirectiveRequest.RETURN:
                reason = str(request.reason) or "fleet return"
                if self.controller.state == MissionState.WAIT_READY:
                    # An unreleased vehicle is already safely grounded.  Make
                    # RETURN idempotently cancel any staged route, including
                    # the pre-stage case where no plan exists yet.
                    try:
                        self.fleet_store.cancel_grounded()
                    except RuntimeError as exc:
                        return DirectiveResponse(False, str(exc))
                    self.params = self.base_params
                    self.controller = MissionController(self.params)
                    # A committed plan followed by RETURN means a release may
                    # have crossed an RPC boundary even when its response was
                    # lost.  WAIT_READY is therefore not terminal proof: emit
                    # the explicit non-flight terminal state expected by the
                    # fleet transaction manager.
                    if plan is not None:
                        self.controller.abort(
                            now,
                            bool(self.state_msg.armed),
                            pose,
                            reason,
                        )
                    self.last_recorded_state = self.controller.state.value
                    self.fleet_return_phase = True
                    return DirectiveResponse(
                        True,
                        "grounded fleet transaction cancelled into {}".format(
                            self.controller.state.value
                        ),
                    )
                if self.controller.state in (
                    MissionState.PRESTREAM,
                    MissionState.SET_OFFBOARD,
                    MissionState.ARMING,
                ):
                    self.controller.abort(
                        now,
                        bool(self.state_msg.armed),
                        pose,
                        reason,
                    )
                    self.fleet_return_phase = True
                    return DirectiveResponse(True, "prearm mission safely cancelled")
                if (
                    self.controller.state == MissionState.ARM_ACK_HOLD
                    or self.controller.arm_transaction_pending
                    or self.controller.state == MissionState.FAILSAFE_LATCHED
                ):
                    self.controller.latch_failsafe(now, pose, reason)
                    self.fleet_return_phase = True
                    return DirectiveResponse(
                        True,
                        "ARM transaction retained in non-recovering fleet failsafe",
                    )
                if self.controller.state == MissionState.WAIT_LAND_CLEARANCE:
                    self.fleet_return_phase = True
                    return DirectiveResponse(True, "return corridor complete; awaiting landing clearance")
                return_path = None
                if self.controller.state in (
                    MissionState.TAKEOFF,
                    MissionState.MISSION,
                    MissionState.HOLDING,
                ):
                    try:
                        return_path = self._build_fleet_return_path(pose)
                    except (TypeError, ValueError, RuntimeError) as exc:
                        self.controller.clear_fleet_return_path()
                        return DirectiveResponse(
                            False,
                            "fleet return corridor construction failed: {}".format(exc),
                        )
                try:
                    accepted = self.controller.request_fleet_return(
                        now,
                        bool(self.state_msg.armed),
                        pose,
                        reason,
                        return_path=return_path,
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    self.controller.clear_fleet_return_path()
                    return DirectiveResponse(
                        False, "fleet return corridor rejected: {}".format(exc)
                    )
                if accepted or self.controller.state in (
                    MissionState.RETURN_TO_HOLD,
                    MissionState.WAIT_LAND_CLEARANCE,
                    MissionState.RETURNING,
                    MissionState.LANDING,
                    MissionState.LANDED_WAIT,
                    MissionState.DISARMING,
                    MissionState.COMPLETE,
                    MissionState.ABORTED,
                    MissionState.FAILSAFE_LATCHED,
                    MissionState.EMERGENCY_LAND,
                ):
                    self.fleet_return_phase = True
                    return DirectiveResponse(True, "fleet return accepted or already active")
                return DirectiveResponse(False, "fleet return is not allowed from current state")
            if directive == DirectiveRequest.LAND_CLEARANCE:
                if not self.fleet_return_phase:
                    return DirectiveResponse(False, "fleet return phase has not been declared")
                if (
                    self.controller.landing_clearance_granted
                    and self.controller.state in (
                        MissionState.RETURNING,
                        MissionState.LANDING,
                        MissionState.LANDED_WAIT,
                        MissionState.DISARMING,
                        MissionState.COMPLETE,
                    )
                ):
                    return DirectiveResponse(
                        True, "landing clearance was already granted"
                    )
                accepted = self.controller.grant_landing_clearance(now)
                return DirectiveResponse(
                    accepted,
                    "landing clearance accepted" if accepted else "landing clearance not allowed",
                )
            return DirectiveResponse(False, "unknown fleet directive")

    def _start_precondition_error_locked(self) -> Tuple[str, Optional[PoseTarget]]:
        """Validate start gates while ``self.lock`` is held."""

        if not self.control_authorized:
            return "real control is not authorized for this process", None
        if self.started_armed_fault:
            return "node observed an already-armed vehicle at startup", None
        if self.controller.state != MissionState.WAIT_READY:
            return "mission state is {}".format(self.controller.state.value), None
        if self.preflight_ready_since is None:
            return "preflight is not healthy", None
        if time.monotonic() - self.preflight_ready_since < self.preflight_stable_duration:
            return "preflight has not remained stable long enough", None
        if self.state_msg is None or self.state_msg.armed:
            return "vehicle must be confirmed disarmed", None
        pose = self._current_pose()
        if pose is None:
            return "home pose is unavailable", None
        return "", pose

    def _reserve_start_locked(self, fleet_plan_identity=None) -> str:
        """Atomically reserve the one legal WAIT_READY -> start transition."""

        if getattr(self, "start_in_progress", False):
            return "mission start is already in progress"
        error, _pose = self._start_precondition_error_locked()
        if error:
            return error
        epoch = int(getattr(self, "start_reservation_epoch", 0)) + 1
        self.start_reservation_epoch = epoch
        self.active_start_reservation_epoch = epoch
        self.start_reservation_cancelled = False
        self.start_reservation_cancel_reason = ""
        self.start_reservation_plan_identity = fleet_plan_identity
        self.start_in_progress = True
        return ""

    def _complete_start_reservation(
        self, reservation_epoch, fleet_plan_identity=None
    ) -> TriggerResponse:
        """Build evidence without holding the telemetry lock, then revalidate."""

        try:
            recorder_error = self._start_flight_evidence()
            if recorder_error:
                return TriggerResponse(False, recorder_error)
            with self.lock:
                if (
                    not getattr(self, "start_in_progress", False)
                    or self.active_start_reservation_epoch != reservation_epoch
                ):
                    return TriggerResponse(False, "mission-start reservation expired")
                if self.start_reservation_cancelled:
                    reason = (
                        self.start_reservation_cancel_reason
                        or "mission-start reservation was cancelled"
                    )
                    pose = self._current_pose() or PoseTarget(0.0, 0.0, 0.0, 0.0)
                    now = rospy.Time.now().to_sec()
                    if not math.isfinite(now):
                        now = 0.0
                    if fleet_plan_identity is not None:
                        try:
                            self.fleet_store.cancel_grounded()
                        except RuntimeError:
                            # A released latch here would violate the epoch
                            # invariant; preserve it and fail closed below.
                            pass
                    self.params = self.base_params
                    self.controller = MissionController(self.params)
                    self.controller.abort(
                        now,
                        bool(self.state_msg is not None and self.state_msg.armed),
                        pose,
                        reason,
                    )
                    self.last_recorded_state = self.controller.state.value
                    self.fleet_return_phase = True
                    return TriggerResponse(
                        False,
                        "mission start cancelled before control transition: {}".format(
                            reason
                        ),
                    )
                error, pose = self._start_precondition_error_locked()
                if error:
                    return TriggerResponse(False, error)
                assert pose is not None
                try:
                    if fleet_plan_identity is not None:
                        self.fleet_store.validate_release(*fleet_plan_identity)
                    mission_now = rospy.Time.now().to_sec()
                    if not math.isfinite(mission_now) or mission_now <= 0.0:
                        return TriggerResponse(False, "ROS simulation time is unavailable")
                    if fleet_plan_identity is not None:
                        # RELEASE has just rechecked the complete strict
                        # preflight contract. Rebase only the already-latched
                        # exit envelope to this current grounded pose so a
                        # minutes-old settling anchor cannot expire during the
                        # two-second PRESTREAM interval.
                        self.preflight_anchor = pose
                        self.preflight_pose_stable_latched = True
                    self.controller.begin(mission_now, pose)
                    if fleet_plan_identity is not None:
                        # controller.begin and the release latch share the same
                        # telemetry lock and validated immutable plan identity.
                        # RETURN cannot interleave between these two operations.
                        self.fleet_store.mark_released(*fleet_plan_identity)
                except (RuntimeError, ValueError) as exc:
                    if self.controller.state != MissionState.WAIT_READY:
                        self.controller.abort(
                            mission_now,
                            bool(self.state_msg is not None and self.state_msg.armed),
                            pose,
                            "release transaction failed after begin: {}".format(exc),
                        )
                    return TriggerResponse(False, str(exc))
                return TriggerResponse(True, "single-UAV mission accepted")
        finally:
            with self.lock:
                if self.active_start_reservation_epoch == reservation_epoch:
                    self.start_in_progress = False
                    self.active_start_reservation_epoch = None
                    self.start_reservation_cancelled = False
                    self.start_reservation_cancel_reason = ""
                    self.start_reservation_plan_identity = None

    def _start_service(self, _request) -> TriggerResponse:
        with self.lock:
            reservation_error = self._reserve_start_locked()
            if reservation_error:
                return TriggerResponse(False, reservation_error)
            reservation_epoch = self.active_start_reservation_epoch
        return self._complete_start_reservation(reservation_epoch)

    def _start_flight_evidence(self) -> str:
        """Start deferred evidence only after every preflight gate has passed."""

        recorder = self.flight_recorder
        run_dir = self.flight_run_dir
        log_root = self.flight_log_root
        if recorder is None or run_dir is None or log_root is None:
            return "flight evidence recorder is required for real control"
        status = recorder.status()
        if status.started:
            return ""
        if not status.enabled:
            return "flight evidence recorder is unavailable: {}".format(status.last_error)
        workspace = Path(__file__).resolve().parents[3]
        current_run_file = workspace / "output/simulation/.runtime/current_run"
        sim_run_id = ""
        try:
            if current_run_file.is_file():
                sim_run_id = Path(
                    current_run_file.read_text(encoding="utf-8").strip()
                ).name
            model_path = Path(str(rospy.get_param(
                "~model_path",
                workspace / "train_result/models/yolo26n_best_fp32_960.onnx",
            )))
            config_path = Path(str(rospy.get_param(
                "~config_path",
                workspace / "src/zhihang_single_uav/config/single_uav.yaml",
            )))
            launch_path = Path(str(rospy.get_param(
                "~launch_path",
                workspace / "src/zhihang_single_uav/launch/single_uav_system.launch",
            )))
            manifest = build_run_manifest(
                run_id=run_dir.name,
                uav_id=self.uav_id,
                workspace=workspace,
                sim_run_id=sim_run_id,
                model_path=model_path,
                effective_parameters={
                    "vehicle_ns": self.vehicle_ns,
                    "command_ns": self.command_ns,
                    "team_ns": self.team_ns,
                    "setpoint_rate_hz": self.rate_hz,
                    "preflight_stable_sec": self.preflight_stable_duration,
                    "preflight_position_tolerance": (
                        self.preflight_position_tolerance
                    ),
                    "preflight_position_exit_tolerance": (
                        self.preflight_position_exit_tolerance
                    ),
                    "preflight_yaw_tolerance": self.preflight_yaw_tolerance,
                    "fleet_origin_clear_vertical_m": (
                        self.fleet_origin_clear_vertical_m
                    ),
                    "prearm_velocity_timeout_sec": self.velocity_timeout,
                    "prearm_velocity_stable_sec": self.prearm_velocity_stable_duration,
                    "prearm_velocity_xy_tolerance_mps": self.prearm_velocity_xy_tolerance,
                    "prearm_velocity_z_tolerance_mps": self.prearm_velocity_z_tolerance,
                    "prearm_velocity_xy_exit_tolerance_mps": (
                        self.prearm_velocity_xy_exit_tolerance
                    ),
                    "prearm_velocity_z_exit_tolerance_mps": (
                        self.prearm_velocity_z_exit_tolerance
                    ),
                    "mission": asdict(self.params),
                    "fleet_plan": (
                        None
                        if self.fleet_store.committed is None
                        else {
                            "plan_id": self.fleet_store.committed.plan_id,
                            "plan_hash": self.fleet_store.committed.plan_hash,
                            "generation": self.fleet_store.committed.generation,
                            "route_length_m": self.fleet_store.committed.route_length_m,
                            "waypoint_count": len(self.fleet_store.committed.waypoints),
                        }
                    ),
                    "require_image": self.require_image,
                    "require_camera_info": self.require_camera_info,
                    "require_pipeline_health": self.require_pipeline_health,
                    "control_authorized": self.control_authorized,
                },
                provenance_files={
                    "team_config": config_path,
                    "team_launch": launch_path,
                    "deploy_script": workspace.parent / "deploy_zhihang.sh",
                    "official_px4_launch": Path.home()
                    / "PX4_Firmware/launch/zhihang2026.launch",
                    "official_world": Path.home()
                    / "PX4_Firmware/Tools/sitl_gazebo/worlds/zhihang2026.world",
                    "official_target_script": Path.home()
                    / "XTDrone/zhihang2026/model_state.py",
                },
            )
        except Exception as exc:
            return "cannot build run manifest: {}".format(exc)
        if self.require_clean_git_for_control and manifest.get("git", {}).get("dirty"):
            return "real-control qualification requires a clean Git worktree"
        if not recorder.start():
            return "flight evidence recorder failed to start: {}".format(
                recorder.status().last_error
            )
        try:
            write_run_manifest(
                run_dir,
                manifest,
                allowed_root=Path(str(rospy.get_param(
                    "~flight_manifest_allowed_root", workspace / "output"
                ))),
            )
        except Exception as exc:
            recorder.close(timeout=2.0)
            return "cannot atomically create run manifest: {}".format(exc)
        return ""

    def _return_service(self, _request) -> TriggerResponse:
        with self.lock:
            if not self.control_authorized or self.state_msg is None:
                return TriggerResponse(False, "real control is not active")
            if self.controller.state not in (
                MissionState.TAKEOFF,
                MissionState.MISSION,
                MissionState.HOLDING,
                MissionState.RETURN_TO_HOLD,
                MissionState.WAIT_LAND_CLEARANCE,
            ):
                return TriggerResponse(
                    False, f"return is not allowed from {self.controller.state.value}"
                )
            now = time.monotonic()
            clock_ok = self._update_clock_guard(now)
            critical, _preflight, _perception, _details = self._health(now, clock_ok)
            if not critical or not self.state_msg.armed:
                return TriggerResponse(False, "fresh armed flight telemetry is required")
            mission_now = getattr(self, "last_ros_time", None)
            if mission_now is None or not math.isfinite(mission_now) or mission_now <= 0.0:
                # Unit adapters that replace the clock guard may not populate
                # the cached ROS time.  The normal runtime always does; using
                # monotonic here is intentionally forbidden because it would
                # mix mission clock domains.
                try:
                    mission_now = rospy.Time.now().to_sec()
                except rospy.ROSException:
                    return TriggerResponse(False, "ROS simulation time is unavailable")
            pose = self._current_pose()
            if pose is None:
                return TriggerResponse(False, "fresh pose is required for return-home")
            if self.params.require_landing_clearance:
                return_path = None
                if self.controller.state in (
                    MissionState.TAKEOFF,
                    MissionState.MISSION,
                    MissionState.HOLDING,
                ):
                    try:
                        return_path = self._build_fleet_return_path(pose)
                    except (TypeError, ValueError, RuntimeError) as exc:
                        self.controller.clear_fleet_return_path()
                        return TriggerResponse(
                            False,
                            "fleet return corridor construction failed: {}".format(
                                exc
                            ),
                        )
                try:
                    accepted = self.controller.request_fleet_return(
                        mission_now,
                        True,
                        pose,
                        "operator requested coordinated return",
                        return_path=return_path,
                    )
                except (TypeError, ValueError, RuntimeError) as exc:
                    self.controller.clear_fleet_return_path()
                    return TriggerResponse(
                        False, "fleet return corridor rejected: {}".format(exc)
                    )
                self.fleet_return_phase = self.fleet_return_phase or accepted
            else:
                accepted = self.controller.request_return(
                    mission_now, True, "operator requested return home"
                )
            if not accepted:
                return TriggerResponse(False, "return-home request was rejected by mission core")
            return TriggerResponse(True, "return-home request accepted")

    def _interval_statistics(self) -> Dict[str, object]:
        recorder = self.flight_recorder
        if recorder is not None:
            return recorder.interval_statistics()
        empty = {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
        return {
            "valid": False,
            "max_samples_per_series": 0,
            "rejected_samples": 0,
            "overflowed_series": [],
            "full": {"loop": dict(empty), "setpoint": dict(empty)},
            "armed": {"loop": dict(empty), "setpoint": dict(empty)},
        }

    def _record_output(
        self,
        *,
        now_mono: float,
        mission_now: float,
        telemetry: Telemetry,
        output,
        disposition: Optional[str],
        details: Dict[str, object],
    ) -> None:
        recorder = self.flight_recorder
        if recorder is None:
            return
        state_value = output.state.value
        transitioned = state_value != self.last_recorded_state
        periodic = now_mono - self.last_event_publish >= 1.0
        if transitioned or output.command is not None or periodic:
            event_type = (
                "transition"
                if transitioned
                else ("command" if output.command is not None else "heartbeat")
            )
            recorder.record_event(
                sim_time=mission_now,
                wall_time=time.time(),
                state=output.state,
                pose=telemetry.pose,
                target=output.target,
                mode=telemetry.mode,
                armed=telemetry.armed,
                landed=telemetry.landed,
                command=output.command,
                disposition=disposition,
                reason=output.reason,
                event_type=event_type,
                extra={
                    "monotonic_time": now_mono,
                    "previous_state": self.last_recorded_state,
                    "waypoint_index": output.waypoint_index,
                    "critical_health": bool(details.get("critical_health", False)),
                    "perception_health": bool(details.get("perception_health", False)),
                    "health": dict(details),
                    "interval_counters": recorder.interval_counters(),
                },
            )
            self.last_event_publish = now_mono
            self.last_recorded_state = state_value

        if (
            not self.terminal_summary_requested
            and output.state in (MissionState.COMPLETE, MissionState.ABORTED)
            and not self.controller.arm_transaction_pending
        ):
            self.terminal_summary_requested = recorder.write_terminal_summary(
                sim_time=mission_now,
                wall_time=time.time(),
                state=output.state,
                pose=telemetry.pose,
                target=output.target,
                mode=telemetry.mode,
                armed=telemetry.armed,
                landed=telemetry.landed,
                command=output.command,
                disposition=disposition,
                reason=output.reason,
                extra={
                    "waypoint_index": output.waypoint_index,
                    "waypoint_count": len(self.params.waypoints),
                    "health": details,
                },
            )

    def _publish_status(
        self,
        now: float,
        preflight: bool,
        perception: bool,
        details: Dict[str, object],
        reported_state: str,
    ) -> None:
        self.state_pub.publish(String(data=reported_state))
        if now - self.last_status_publish < 0.5:
            return
        self.last_status_publish = now
        preflight_ready, preflight_stable_sec = self._preflight_contract(
            now, preflight
        )
        payload = {
            "state": reported_state,
            "control_authorized": self.control_authorized,
            "preflight_ready": preflight_ready,
            "preflight_stable_sec": preflight_stable_sec,
            "perception_ready": perception,
            "interface_detail": self.interface_detail,
            "waypoint_index": self.controller.waypoint_index,
            "reason": self.controller.reason,
            "arm_request_published": self.arm_request_published,
            "arm_transaction_pending": self.controller.arm_transaction_pending,
            "arm_transaction_acknowledged": (
                self.controller.arm_transaction_acknowledged
            ),
            "interval_counters": (
                None
                if self.flight_recorder is None
                else self.flight_recorder.interval_counters()
            ),
            "flight_recorder": (
                None
                if self.flight_recorder is None
                else vars(self.flight_recorder.status())
            ),
            "health": details,
        }
        self.status_pub.publish(String(data=json.dumps(payload, sort_keys=True)))
        self._publish_fleet_status(
            now, perception, details, preflight=preflight
        )

    def _preflight_contract(
        self, now: float, preflight: bool
    ) -> Tuple[bool, float]:
        """Return strict local readiness and its current continuous duration."""

        since = self.preflight_ready_since
        if not preflight or since is None:
            return False, 0.0
        stable_sec = max(0.0, float(now) - float(since))
        return stable_sec >= self.preflight_stable_duration, stable_sec

    def _update_preflight_pose_gate(
        self, now: float, raw_preflight: bool
    ) -> Dict[str, object]:
        """Update the grounded pose Schmitt gate and expose its audit state."""

        current = self._current_pose() if raw_preflight else None
        position_drift = None
        yaw_drift = None
        gate_state = "RAW_PREFLIGHT_INVALID"
        was_latched = self.preflight_pose_stable_latched

        if not raw_preflight:
            self.preflight_ready_since = None
            self.preflight_anchor = None
            self.preflight_pose_stable_latched = False
        elif current is None:
            gate_state = "POSE_MISSING"
            self.preflight_ready_since = None
            self.preflight_anchor = None
            self.preflight_pose_stable_latched = False
        elif self.preflight_ready_since is None or self.preflight_anchor is None:
            gate_state = "QUALIFYING_ENTRY"
            self.preflight_ready_since = now
            self.preflight_anchor = current
            self.preflight_pose_stable_latched = False
            position_drift = 0.0
            yaw_drift = 0.0
        else:
            anchor = self.preflight_anchor
            position_drift = math.sqrt(
                (current.x - anchor.x) ** 2
                + (current.y - anchor.y) ** 2
                + (current.z - anchor.z) ** 2
            )
            yaw_drift = abs(
                math.atan2(
                    math.sin(current.yaw - anchor.yaw),
                    math.cos(current.yaw - anchor.yaw),
                )
            )
            position_limit = (
                self.preflight_position_exit_tolerance
                if was_latched
                else self.preflight_position_tolerance
            )
            if (
                position_drift > position_limit
                or yaw_drift > self.preflight_yaw_tolerance
            ):
                gate_state = (
                    "EXIT_THRESHOLD_EXCEEDED"
                    if was_latched
                    else "ENTRY_THRESHOLD_EXCEEDED"
                )
                self.preflight_ready_since = now
                self.preflight_anchor = current
                self.preflight_pose_stable_latched = False
            elif was_latched:
                gate_state = "LATCHED"
            elif now - self.preflight_ready_since >= self.preflight_stable_duration:
                gate_state = "LATCHED"
                self.preflight_pose_stable_latched = True
            else:
                gate_state = "QUALIFYING_ENTRY"

        active_band = "exit" if self.preflight_pose_stable_latched else "entry"
        active_position_tolerance = (
            self.preflight_position_exit_tolerance
            if self.preflight_pose_stable_latched
            else self.preflight_position_tolerance
        )
        stable_for = (
            0.0
            if self.preflight_ready_since is None
            else max(0.0, now - self.preflight_ready_since)
        )
        return {
            "preflight_pose_gate_state": gate_state,
            "preflight_pose_stable_latched": self.preflight_pose_stable_latched,
            "preflight_pose_stable_sec": stable_for,
            "preflight_pose_position_drift_m": position_drift,
            "preflight_pose_yaw_drift_rad": yaw_drift,
            "preflight_pose_active_threshold_band": active_band,
            "preflight_pose_active_position_tolerance_m": active_position_tolerance,
            "preflight_pose_entry_position_tolerance_m": (
                self.preflight_position_tolerance
            ),
            "preflight_pose_exit_position_tolerance_m": (
                self.preflight_position_exit_tolerance
            ),
            "preflight_pose_yaw_tolerance_rad": self.preflight_yaw_tolerance,
        }

    def _publish_fleet_status(
        self,
        now: float,
        perception: bool,
        details: Dict[str, object],
        preflight: Optional[bool] = None,
    ) -> None:
        publisher = self.fleet_status_pub
        if publisher is None:
            return
        plan = self.fleet_store.committed or self.fleet_store.staged
        message = FleetUavStatus()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = "map"
        message.uav_index = self.uav_id
        message.plan_id = "" if plan is None else plan.plan_id
        message.plan_hash = "" if plan is None else plan.plan_hash
        message.generation = 0 if plan is None else plan.generation
        total = len(self.params.waypoints) if self.fleet_store.committed else 0
        progress = 0.0 if total <= 0 else min(1.0, self.controller.waypoint_index / float(total))
        message.progress_ratio = progress
        message.lane_id = min(7, int(progress * 8.0)) if total else 0
        message.segment_id = message.lane_id
        state = self.controller.state.value
        if getattr(self, "start_in_progress", False):
            state = (
                "RELEASE_PENDING"
                if getattr(self, "start_reservation_plan_identity", None) is not None
                else "START_RESERVED"
            )
        if self.controller.state == MissionState.WAIT_LAND_CLEARANCE:
            state = "WAIT_LAND_CLEARANCE" if self.fleet_return_phase else "ROUTE_COMPLETE"
        message.mission_state = state
        message.connected = bool(self.state_msg is not None and self.state_msg.connected)
        message.armed = bool(self.state_msg is not None and self.state_msg.armed)
        message.landed = self._landed(now) is True
        message.transform_ready = self.world_from_local is not None
        message.perception_ready = bool(perception)
        # Unit-level callers predating the explicit argument are interpreted
        # from the same continuous-window state.  Production publication
        # always supplies the current raw preflight result above.
        current_preflight = (
            self.preflight_ready_since is not None
            if preflight is None
            else bool(preflight)
        )
        (
            message.preflight_ready,
            message.preflight_stable_sec,
        ) = self._preflight_contract(now, current_preflight)
        message.healthy = bool(
            details.get("critical_health", False)
            and not self.watchdog_tripped.is_set()
            and not self.timing_fault
        )
        message.failure_reason = "" if message.healthy else (
            self.controller.reason or self._critical_failure_reason(details)
        )
        message.origin_clear = False
        pose = self._current_pose()
        home = self.controller.home
        if pose is not None and self.world_from_local is not None:
            world_pose = self.world_from_local.local_to_world(
                MapPoint(pose.x, pose.y, pose.z, pose.yaw)
            )
            message.position_map.x = world_pose.x
            message.position_map.y = world_pose.y
            message.position_map.z = world_pose.z
        if pose is not None and home is not None and message.armed and not message.landed:
            horizontal_clear = math.hypot(pose.x - home.x, pose.y - home.y) > 100.0
            vertical_clear = bool(
                self.controller.state in (MissionState.TAKEOFF, MissionState.MISSION)
                and pose.z - home.z >= self.fleet_origin_clear_vertical_m
            )
            message.origin_clear = horizontal_clear or vertical_clear
        publisher.publish(message)

    def spin(self) -> None:
        period = 1.0 / self.rate_hz
        next_tick = time.monotonic()
        while not rospy.is_shutdown():
            now = time.monotonic()
            if self.last_loop_wall is not None:
                interval = now - self.last_loop_wall
                if math.isfinite(interval) and interval >= 0.0:
                    recorder = self.flight_recorder
                    if recorder is not None and recorder.accepting_intervals:
                        armed = bool(self.state_msg is not None and self.state_msg.armed)
                        if not recorder.record_interval("loop", interval, armed=armed):
                            self.timing_fault = True
            self.last_loop_wall = now
            with self.lock:
                clock_ok = self._update_clock_guard(now)
                critical, preflight, perception, details = self._health(now, clock_ok)
                details["critical_health"] = critical
                details["perception_health"] = perception
                prearm_hold = self._prearm_health_hold(
                    now, critical, perception, details
                )
                details.update(self._update_preflight_pose_gate(now, preflight))

                pose = self._current_pose()
                if (
                    self.timing_fault
                    and pose is not None
                    and self.controller.state not in (
                        MissionState.WAIT_READY,
                        MissionState.COMPLETE,
                        MissionState.ABORTED,
                        MissionState.FAILSAFE_LATCHED,
                        MissionState.EMERGENCY_LAND,
                    )
                ):
                    mission_clock = rospy.Time.now().to_sec()
                    self.controller.abort(
                        mission_clock,
                        bool(self.state_msg is not None and self.state_msg.armed),
                        pose,
                        "exact interval evidence overflowed or rejected a sample",
                    )
                if self.controller.state == MissionState.WAIT_READY:
                    if pose is not None:
                        preview = self.controller.preview_takeoff_target(pose)
                        self.shadow_pose_pub.publish(self._to_pose_msg(preview))
                    reported = "SHADOW_READY" if preflight and not self.control_authorized else "WAIT_READY"
                    self._publish_status(now, preflight, perception, details, reported)
                elif prearm_hold:
                    # Do not advance the state machine or emit a new actuator
                    # command/target from stale telemetry.  XTDrone continues
                    # publishing the last safe home hold setpoint.
                    self._publish_status(now, False, perception, details, "PREARM_HOLD")
                elif pose is not None and self.state_msg is not None:
                    telemetry = Telemetry(
                        pose=pose,
                        connected=self.state_msg.connected,
                        armed=self.state_msg.armed,
                        mode=self.state_msg.mode,
                        landed=self._landed(now),
                        ground_motion_stable=bool(
                            details.get("ground_motion_stable", False)
                        ),
                    )
                    mission_now = rospy.Time.now().to_sec()
                    if (
                        self.params.require_landing_clearance
                        and self.controller.state == MissionState.MISSION
                        and self.world_from_local is not None
                        and self.controller.home is not None
                    ):
                        try:
                            corridor = self._build_fleet_return_path(pose)
                            self.controller.prepare_fleet_return_path(
                                pose, corridor
                            )
                        except (TypeError, ValueError, RuntimeError) as exc:
                            self.controller.clear_fleet_return_path()
                            rospy.logerr_throttle(
                                2.0,
                                "fleet return corridor preparation failed: %s",
                                exc,
                            )
                    output = self.controller.update(
                        mission_now,
                        telemetry,
                        critical,
                        perception,
                        command_now=now,
                        critical_health_reason=self._critical_failure_reason(details),
                    )
                    details["arm_transaction_pending"] = (
                        self.controller.arm_transaction_pending
                    )
                    details["arm_transaction_acknowledged"] = (
                        self.controller.arm_transaction_acknowledged
                    )
                    command_rejected = False
                    command_disposition = None
                    if output.command is not None:
                        disposition = self._command_disposition(
                            output.command, critical, perception
                        )
                        command_disposition = disposition
                        if disposition == "publish":
                            assert self.actual_cmd_pub is not None
                            self.actual_cmd_pub.publish(String(data=output.command))
                            if output.command == "ARM":
                                output = self._commit_arm_publication(
                                    mission_now, pose, output
                                )
                                details["arm_transaction_pending"] = (
                                    self.controller.arm_transaction_pending
                                )
                                details["arm_transaction_acknowledged"] = (
                                    self.controller.arm_transaction_acknowledged
                                )
                        elif disposition == "suppress":
                            rospy.loginfo_throttle(
                                2.0,
                                "ARM request already published; waiting for MAVROS State "
                                "acknowledgement",
                            )
                        else:
                            command_rejected = True
                            rospy.logerr("Actuator rejected unsafe command %s", output.command)
                            if self.state_msg.armed:
                                self.controller.latch_failsafe(
                                    mission_now, pose, "actuator command guard rejection"
                                )
                            else:
                                self.controller.abort(
                                    mission_now,
                                    False,
                                    pose,
                                    "actuator command guard rejection",
                                )
                    # The PRESTREAM ground target must reach XTDrone even if the
                    # HOVER command health gate is briefly unsatisfied.  XTDrone
                    # only forwards a usable LOCAL_NED setpoint after the first
                    # cmd_pose_enu message; without it PX4 enters OFFBOARD with
                    # the default frame-0 setpoint, treats offboard as lost, and
                    # never applies takeoff thrust.  The home target is safe to
                    # publish while the vehicle is disarmed and watchdog-untripped.
                    prestream_ground_target = (
                        self.controller.state == MissionState.PRESTREAM
                        and output.target is not None
                        and command_rejected
                        and self._target_safe(output.target)
                        and self.state_msg is not None
                        and not self.state_msg.armed
                        and self.control_authorized
                        and not self.watchdog_tripped.is_set()
                    )
                    if (
                        self.controller.state
                        in (
                            MissionState.PRESTREAM,
                            MissionState.SET_OFFBOARD,
                            MissionState.ARMING,
                            MissionState.ARM_ACK_HOLD,
                            MissionState.TAKEOFF,
                        )
                        and pose is not None
                    ):
                        rospy.loginfo_throttle(
                            1.0,
                            "takeoff handoff state=%s cmd=%s disposition=%s "
                            "watchdog_ok=%s tripped=%s critical=%s perception=%s "
                            "armed=%s target_z=%.2f",
                            self.controller.state.value,
                            output.command,
                            command_disposition,
                            self._watchdog_ok(now),
                            self.watchdog_tripped.is_set(),
                            critical,
                            perception,
                            bool(self.state_msg is not None and self.state_msg.armed),
                            output.target.z if output.target is not None else float("nan"),
                        )
                    if output.target is not None and (
                        not command_rejected or prestream_ground_target
                    ):
                        pose_msg = self._to_pose_msg(output.target)
                        self.shadow_pose_pub.publish(pose_msg)
                        target_rejection = self._target_rejection_reason(output.target)
                        watchdog_allows_publish = (
                            self._watchdog_ok(now) or prestream_ground_target
                        )
                        if (
                            self.control_authorized
                            and target_rejection is None
                            and watchdog_allows_publish
                        ):
                            assert self.actual_pose_pub is not None
                            self.actual_pose_pub.publish(pose_msg)
                            if self.last_setpoint_wall is not None:
                                setpoint_interval = now - self.last_setpoint_wall
                                if math.isfinite(setpoint_interval) and setpoint_interval >= 0.0:
                                    recorder = self.flight_recorder
                                    if recorder is not None and recorder.accepting_intervals:
                                        if not recorder.record_interval(
                                            "setpoint",
                                            setpoint_interval,
                                            armed=bool(
                                                self.state_msg is not None
                                                and self.state_msg.armed
                                            ),
                                        ):
                                            self.timing_fault = True
                            self.last_setpoint_wall = now
                            self.last_actual_target = output.target
                            self.last_actual_target_state = output.state
                        elif self.control_authorized and target_rejection is not None:
                            rospy.logerr_throttle(
                                2.0,
                                "Position target rejected by sanitizer: %s "
                                "state=%s target=(%.2f, %.2f, %.2f, %.2f)",
                                target_rejection,
                                self.controller.state.value,
                                output.target.x,
                                output.target.y,
                                output.target.z,
                                output.target.yaw,
                            )
                            if self.controller.state not in (
                                MissionState.ABORTED,
                                MissionState.COMPLETE,
                            ):
                                self.controller.abort(
                                    mission_now,
                                    self.state_msg.armed,
                                    pose,
                                    "target sanitizer rejection: {}".format(
                                        target_rejection
                                    ),
                                )
                        elif self.control_authorized and not watchdog_allows_publish:
                            # A watchdog trip is a control-authority rejection,
                            # not an invalid coordinate.  The watchdog owns the
                            # failsafe action; do not abort or emit at 15 Hz.
                            rospy.logwarn_throttle(
                                5.0,
                                "Position target publication blocked by watchdog "
                                "state=%s",
                                self.controller.state.value,
                            )
                    self._record_output(
                        now_mono=now,
                        mission_now=mission_now,
                        telemetry=telemetry,
                        output=output,
                        disposition=command_disposition,
                        details=details,
                    )
                    self._publish_status(
                        now, preflight, perception, details, output.state.value
                    )
                else:
                    self._publish_status(
                        now, preflight, perception, details, self.controller.state.value
                    )

            next_tick += period
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0.0:
                time.sleep(sleep_for)
            else:
                next_tick = time.monotonic()


if __name__ == "__main__":
    try:
        SingleUavMissionNode().spin()
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        pass
