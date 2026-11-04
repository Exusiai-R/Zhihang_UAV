"""ROS-independent mission state machine.

This module intentionally contains no ROS imports.  It can be tested without a
ROS master and keeps all arming decisions outside callbacks and message glue.
"""

from dataclasses import dataclass
from enum import Enum
from math import atan2, cos, hypot, isfinite, sin, sqrt
from typing import Optional, Sequence, Tuple


class MissionState(str, Enum):
    WAIT_READY = "WAIT_READY"
    PRESTREAM = "PRESTREAM"
    SET_OFFBOARD = "SET_OFFBOARD"
    ARMING = "ARMING"
    # The ARM command was published, but MAVROS State has not yet provided a
    # definitive armed acknowledgement.  This is a potentially armed state:
    # it must never be collapsed into a normal grounded abort.
    ARM_ACK_HOLD = "ARM_ACK_HOLD"
    TAKEOFF = "TAKEOFF"
    MISSION = "MISSION"
    FOLLOWING = "FOLLOWING"
    HOLDING = "HOLDING"
    RETURN_TO_HOLD = "RETURN_TO_HOLD"
    WAIT_LAND_CLEARANCE = "WAIT_LAND_CLEARANCE"
    RETURNING = "RETURNING"
    LANDING = "LANDING"
    LANDED_WAIT = "LANDED_WAIT"
    DISARMING = "DISARMING"
    FAILSAFE_LATCHED = "FAILSAFE_LATCHED"
    EMERGENCY_LAND = "EMERGENCY_LAND"
    COMPLETE = "COMPLETE"
    ABORTED = "ABORTED"


class RosTimeStampGuard:
    """Reject frozen, stale, future-dated, or backwards ROS timestamps."""

    def __init__(self) -> None:
        self.last_stamp: Optional[float] = None
        self.last_progress_at: Optional[float] = None
        self.fault = False

    def observe(self, stamp: float, received_at: float) -> None:
        if not isfinite(stamp) or not isfinite(received_at) or stamp < 0.0:
            self.fault = True
            return
        if stamp == 0.0:
            return
        if self.last_stamp is not None and stamp < self.last_stamp - 1e-9:
            self.fault = True
            return
        if self.last_stamp is None or stamp > self.last_stamp + 1e-9:
            self.last_stamp = stamp
            self.last_progress_at = received_at

    def healthy(
        self,
        now: float,
        ros_now: float,
        progress_timeout: float,
        stamp_age_timeout: float,
        future_tolerance: float = 0.05,
    ) -> bool:
        if (
            self.fault
            or self.last_stamp is None
            or self.last_progress_at is None
            or not all(isfinite(value) for value in (now, ros_now))
        ):
            return False
        stamp_age = ros_now - self.last_stamp
        return (
            now - self.last_progress_at <= progress_timeout
            and -future_tolerance <= stamp_age <= stamp_age_timeout
        )


@dataclass(frozen=True)
class PoseTarget:
    x: float
    y: float
    z: float
    yaw: float = 0.0


@dataclass(frozen=True)
class Waypoint:
    x: float
    y: float
    z: float
    yaw: float = 0.0
    hold: float = 1.0


@dataclass(frozen=True)
class Telemetry:
    pose: PoseTarget
    connected: bool
    armed: bool
    mode: str
    landed: Optional[bool] = None
    ground_motion_stable: bool = True


@dataclass(frozen=True)
class MissionParameters:
    waypoints: Tuple[Waypoint, ...] = ()
    waypoints_relative: bool = True
    prestream_duration: float = 2.0
    takeoff_altitude: float = 10.0
    return_altitude: float = 10.0
    position_tolerance: float = 1.0
    # Zero keeps precise stop-at-waypoint behaviour.  Fleet coverage enables a
    # bounded radius so collinear, zero-hold waypoints are handed over before
    # PX4 brakes to a stop every 50 metres.
    fly_through_radius: float = 0.0
    # A separate bounded radius lets a zero-hold route corner hand over before
    # PX4 brakes to the strict one-metre waypoint tolerance.  Zero preserves
    # the original stop-at-turn contract for non-fleet profiles.
    corner_fly_through_radius: float = 0.0
    altitude_tolerance: float = 0.6
    yaw_tolerance: float = 0.35
    takeoff_hold: float = 1.0
    return_hold: float = 1.0
    landed_hold: float = 2.0
    landed_altitude_tolerance: float = 0.35
    landing_rate: float = 0.5
    command_retry_interval: float = 1.0
    mode_timeout: float = 10.0
    arm_timeout: float = 10.0
    takeoff_timeout: float = 45.0
    waypoint_timeout: float = 90.0
    progress_timeout: float = 20.0
    progress_min_delta: float = 0.5
    return_timeout: float = 90.0
    landing_timeout: float = 90.0
    disarm_timeout: float = 15.0
    failsafe_land_delay: float = 5.0
    max_step_dt: float = 0.2
    takeoff_radius: float = 100.0
    max_mission_radius: float = 80.0
    max_altitude: float = 30.0
    geofence_margin: float = 5.0
    max_command_attempts: int = 3
    require_landing_clearance: bool = False
    follow_enabled: bool = False
    follow_altitude: float = 15.0
    follow_cruise_altitude: float = 26.0
    follow_descend_after_sec: float = 5.0
    follow_radius: float = 8.0
    follow_max_sec: float = 120.0
    follow_stale_sec: float = 5.0
    follow_hold: float = 0.5

    def __post_init__(self) -> None:
        positive = {
            "prestream_duration": self.prestream_duration,
            "takeoff_altitude": self.takeoff_altitude,
            "return_altitude": self.return_altitude,
            "position_tolerance": self.position_tolerance,
            "altitude_tolerance": self.altitude_tolerance,
            "yaw_tolerance": self.yaw_tolerance,
            "takeoff_hold": self.takeoff_hold,
            "return_hold": self.return_hold,
            "landed_hold": self.landed_hold,
            "landed_altitude_tolerance": self.landed_altitude_tolerance,
            "landing_rate": self.landing_rate,
            "command_retry_interval": self.command_retry_interval,
            "mode_timeout": self.mode_timeout,
            "arm_timeout": self.arm_timeout,
            "takeoff_timeout": self.takeoff_timeout,
            "waypoint_timeout": self.waypoint_timeout,
            "progress_timeout": self.progress_timeout,
            "progress_min_delta": self.progress_min_delta,
            "return_timeout": self.return_timeout,
            "landing_timeout": self.landing_timeout,
            "disarm_timeout": self.disarm_timeout,
            "max_step_dt": self.max_step_dt,
            "takeoff_radius": self.takeoff_radius,
            "max_mission_radius": self.max_mission_radius,
            "max_altitude": self.max_altitude,
            "geofence_margin": self.geofence_margin,
            "failsafe_land_delay": self.failsafe_land_delay,
            "follow_altitude": self.follow_altitude,
            "follow_cruise_altitude": self.follow_cruise_altitude,
            "follow_descend_after_sec": self.follow_descend_after_sec,
            "follow_radius": self.follow_radius,
            "follow_max_sec": self.follow_max_sec,
            "follow_stale_sec": self.follow_stale_sec,
            "follow_hold": self.follow_hold,
        }
        invalid = [
            name
            for name, value in positive.items()
            if not isfinite(value) or value <= 0.0
        ]
        if invalid:
            raise ValueError("mission parameters must be positive: " + ", ".join(invalid))
        if self.takeoff_altitude > self.max_altitude or self.return_altitude > self.max_altitude:
            raise ValueError("takeoff and return altitudes must not exceed max_altitude")
        if self.yaw_tolerance > 3.141592653589793:
            raise ValueError("yaw_tolerance must not exceed pi")
        if type(self.follow_enabled) is not bool:
            raise ValueError("follow_enabled must be boolean")
        if (
            not isfinite(self.fly_through_radius)
            or self.fly_through_radius < 0.0
            or not isfinite(self.corner_fly_through_radius)
            or self.corner_fly_through_radius < 0.0
        ):
            raise ValueError("fly-through radii must be finite and non-negative")
        if self.max_command_attempts < 1:
            raise ValueError("max_command_attempts must be at least one")
        if type(self.require_landing_clearance) is not bool:
            raise ValueError("require_landing_clearance must be boolean")
        for waypoint in self.waypoints:
            values = (waypoint.x, waypoint.y, waypoint.z, waypoint.yaw, waypoint.hold)
            if not all(isfinite(value) for value in values):
                raise ValueError("waypoints must contain finite values")
            if waypoint.hold < 0.0:
                raise ValueError("waypoint hold time cannot be negative")
            if self.waypoints_relative:
                if hypot(waypoint.x, waypoint.y) > self.max_mission_radius:
                    raise ValueError("relative waypoint exceeds max_mission_radius")
                if waypoint.z < 0.0 or waypoint.z > self.max_altitude:
                    raise ValueError("relative waypoint altitude is outside the safety envelope")


@dataclass(frozen=True)
class MissionOutput:
    state: MissionState
    target: Optional[PoseTarget]
    command: Optional[str]
    waypoint_index: int
    reason: str = ""


class MissionController:
    """Deterministic single-UAV mission controller.

    The caller must explicitly invoke :meth:`begin`; construction alone can
    never arm or publish a command.
    """

    _AIRBORNE_STATES = {
        MissionState.TAKEOFF,
        MissionState.MISSION,
        MissionState.FOLLOWING,
        MissionState.HOLDING,
        MissionState.RETURN_TO_HOLD,
        MissionState.WAIT_LAND_CLEARANCE,
        MissionState.RETURNING,
        MissionState.LANDING,
        MissionState.FAILSAFE_LATCHED,
        MissionState.EMERGENCY_LAND,
    }

    def __init__(self, params: MissionParameters):
        self.params = params
        self.state = MissionState.WAIT_READY
        self.home: Optional[PoseTarget] = None
        self.waypoint_index = 0
        self.state_entered = 0.0
        self.reached_since: Optional[float] = None
        self.last_command_at = float("-inf")
        self.command_attempts = 0
        self.last_step_at: Optional[float] = None
        self.landing_target_z: Optional[float] = None
        self.failsafe_target: Optional[PoseTarget] = None
        self.failsafe_target_sent = False
        self.failsafe_hover_sent = False
        self.failsafe_loiter_sent = False
        self.prestream_hover_sent = False
        self.landing_clearance_granted = False
        self.fleet_return_path: Tuple[PoseTarget, ...] = ()
        self.fleet_return_index = 0
        self.hold_target: Optional[PoseTarget] = None
        self.hold_resume_state: Optional[MissionState] = None
        self.landing_wait_target: Optional[PoseTarget] = None
        self.best_target_distance: Optional[float] = None
        self.last_progress_at: Optional[float] = None
        self.follow_target: Optional[PoseTarget] = None
        self.follow_target_stamp: float = 0.0
        self.follow_started_at: Optional[float] = None
        self.follow_resume_index: int = 0
        self.follow_velocity_xy: Tuple[float, float] = (0.0, 0.0)
        self.follow_deadline_at: Optional[float] = None
        self.arm_transaction_pending = False
        self.arm_transaction_acknowledged = False
        self.arm_ack_hold_reported = False
        self.reason = ""

    @property
    def terminal(self) -> bool:
        return self.state in (MissionState.COMPLETE, MissionState.ABORTED)

    def preview_takeoff_target(self, home: PoseTarget) -> PoseTarget:
        return PoseTarget(home.x, home.y, home.z + self.params.takeoff_altitude, home.yaw)

    def set_follow_target(
        self,
        now: float,
        target: Optional[PoseTarget],
        velocity_xy: Sequence[float] = (0.0, 0.0),
        budget_sec: Optional[float] = None,
    ) -> None:
        """Provide the latest confirmed dynamic-target world pose (or None).

        ``target`` must already satisfy the runtime safety envelope.  When the
        controller is in MISSION and follow is enabled, the next update
        transitions to FOLLOWING; while FOLLOWING, a fresh target keeps the
        aircraft on the mover and a stale/None target returns it to MISSION.
        """
        if target is None:
            self.follow_target = None
            self.follow_deadline_at = None
            return
        if not all(isfinite(value) for value in (target.x, target.y, target.z, target.yaw)):
            raise ValueError("follow target must contain finite values")
        self.follow_target = target
        self.follow_target_stamp = now
        if len(velocity_xy) != 2 or not all(
                isfinite(float(value)) for value in velocity_xy):
            raise ValueError("follow velocity must contain two finite values")
        self.follow_velocity_xy = (
            float(velocity_xy[0]), float(velocity_xy[1]))
        if budget_sec is not None:
            if not isfinite(float(budget_sec)) or float(budget_sec) <= 0.0:
                raise ValueError("follow budget must be positive and finite")
            proposed = now + min(self.params.follow_max_sec, float(budget_sec))
            self.follow_deadline_at = (
                proposed if self.state != MissionState.FOLLOWING
                or self.follow_deadline_at is None
                else min(self.follow_deadline_at, proposed))

    def begin(self, now: float, home: PoseTarget) -> None:
        if self.state != MissionState.WAIT_READY:
            raise RuntimeError("mission can only begin from WAIT_READY")
        if not all(isfinite(value) for value in (home.x, home.y, home.z, home.yaw)):
            raise ValueError("home pose must contain finite values")
        if hypot(home.x, home.y) > self.params.takeoff_radius:
            raise ValueError("home pose is outside the 100 m takeoff/landing circle")
        if not self.params.waypoints_relative:
            for waypoint in self.params.waypoints:
                if hypot(waypoint.x - home.x, waypoint.y - home.y) > self.params.max_mission_radius:
                    raise ValueError("absolute waypoint exceeds max_mission_radius")
                relative_altitude = waypoint.z - home.z
                if relative_altitude < 0.0 or relative_altitude > self.params.max_altitude:
                    raise ValueError("absolute waypoint altitude is outside the safety envelope")
        self.home = home
        self.waypoint_index = 0
        self.reason = ""
        self.last_step_at = now
        self.prestream_hover_sent = False
        self.landing_clearance_granted = False
        self.landing_wait_target = None
        self.fleet_return_path = ()
        self.fleet_return_index = 0
        self.arm_transaction_pending = False
        self.arm_transaction_acknowledged = False
        self.arm_ack_hold_reported = False
        self._transition(MissionState.PRESTREAM, now)

    def note_arm_request_published(self, now: float) -> None:
        """Commit the one-way ARM transport transaction.

        The mission core emits an ARM intent while in :class:`ARMING`, but the
        ROS adapter alone knows whether that intent was actually published.
        Once published, retrying is forbidden and a disarmed State sample can
        no longer prove that arming will not be acknowledged later.
        """

        if not isfinite(now):
            raise ValueError("ARM publication time must be finite")
        if self.state != MissionState.ARMING:
            raise RuntimeError("ARM publication can only be committed from ARMING")
        if self.arm_transaction_pending or self.arm_transaction_acknowledged:
            raise RuntimeError("ARM publication transaction was already committed")
        self.arm_transaction_pending = True
        self.arm_ack_hold_reported = False
        self._transition(MissionState.ARM_ACK_HOLD, now)

    def request_return(self, now: float, armed: bool, reason: str) -> bool:
        if self.state not in (
            MissionState.TAKEOFF,
            MissionState.MISSION,
            MissionState.FOLLOWING,
            MissionState.HOLDING,
            MissionState.RETURN_TO_HOLD,
            MissionState.WAIT_LAND_CLEARANCE,
        ):
            return False
        self.reason = reason
        if armed and self.home is not None:
            self._transition(MissionState.RETURNING, now)
            return True
        self._transition(MissionState.ABORTED, now)
        return False

    def prepare_fleet_return_path(
        self,
        pose: PoseTarget,
        path: Sequence[PoseTarget],
    ) -> None:
        """Validate and stage a sanitizer-compatible fleet recovery path."""

        if self.home is None or not self.params.require_landing_clearance:
            raise RuntimeError("fleet return path requires an active fleet mission")
        points = tuple(path)
        if len(points) < 2 or len(points) > 128:
            raise ValueError("fleet return path must contain 2 through 128 points")
        if not all(
            isinstance(point, PoseTarget)
            and all(isfinite(value) for value in (point.x, point.y, point.z, point.yaw))
            for point in points
        ):
            raise ValueError("fleet return path contains an invalid pose")
        if self._target_distance(pose, points[0]) > 1e-3:
            raise ValueError("fleet return path must start at the observed pose")
        if any(
            self._target_distance(first, second) > 50.001
            for first, second in zip(points, points[1:])
        ):
            raise ValueError("fleet return path contains a target step over 50 m")
        expected_hold = self._fleet_return_hold_target()
        if self._target_distance(points[-1], expected_hold) > 1e-3:
            raise ValueError("fleet return path does not end at the audited hold")
        for point in points:
            if (
                hypot(point.x - self.home.x, point.y - self.home.y)
                > self.params.max_mission_radius
                or point.z - self.home.z < -0.2
                or point.z - self.home.z > self.params.max_altitude
            ):
                raise ValueError("fleet return path leaves the mission safety envelope")
        self.fleet_return_path = points
        self.fleet_return_index = 0

    def clear_fleet_return_path(self) -> None:
        """Invalidate a previously prepared dynamic corridor fail-closed."""

        self.fleet_return_path = ()
        self.fleet_return_index = 0

    def request_fleet_return(
        self,
        now: float,
        armed: bool,
        pose: PoseTarget,
        reason: str,
        return_path: Optional[Sequence[PoseTarget]] = None,
    ) -> bool:
        """Enter the fleet's layered return corridor before landing.

        A fleet return must never send all aircraft directly to their nearby
        home positions.  Each vehicle first flies to the last audited waypoint
        (its altitude-separated return hold), then waits for sequential landing
        clearance.  A repeated request is idempotent.
        """

        if not isfinite(now) or not all(
            isfinite(value) for value in (pose.x, pose.y, pose.z, pose.yaw)
        ):
            raise ValueError("fleet return requires a finite clock and pose")
        if not self.params.require_landing_clearance:
            return self.request_return(now, armed, reason)
        if self.landing_clearance_granted or self.state in (
            MissionState.RETURNING,
            MissionState.LANDING,
            MissionState.LANDED_WAIT,
            MissionState.DISARMING,
            MissionState.COMPLETE,
        ):
            # A delayed/retried RETURN must never revoke an already granted
            # landing transaction and send the aircraft back to the hold.
            self.reason = reason
            return bool(self.home is not None and (armed or self.terminal))
        if self.state in (MissionState.RETURN_TO_HOLD, MissionState.WAIT_LAND_CLEARANCE):
            self.reason = reason
            return bool(armed and self.home is not None)
        if self.state not in (
            MissionState.TAKEOFF,
            MissionState.MISSION,
            MissionState.FOLLOWING,
            MissionState.HOLDING,
            MissionState.RETURNING,
        ):
            return False
        self.reason = reason
        if not armed or self.home is None or not self.params.waypoints:
            self._transition(MissionState.ABORTED, now)
            return False
        if return_path is not None:
            self.prepare_fleet_return_path(pose, return_path)
        if (
            not self.fleet_return_path
            or self._target_distance(pose, self.fleet_return_path[0]) > 1e-3
        ):
            raise RuntimeError("audited fleet return corridor is unavailable")
        self.landing_wait_target = None
        self._transition(MissionState.RETURN_TO_HOLD, now)
        return True

    def grant_landing_clearance(self, now: float) -> bool:
        """Release a fleet mission from its safe return-corridor hold."""

        if not isfinite(now):
            raise ValueError("mission clock must be finite")
        if self.state != MissionState.WAIT_LAND_CLEARANCE:
            return False
        self.landing_clearance_granted = True
        self.landing_wait_target = None
        self._transition(MissionState.RETURNING, now)
        return True

    def request_hold(self, now: float, pose: PoseTarget) -> bool:
        if not isfinite(now) or not all(isfinite(value) for value in (pose.x, pose.y, pose.z, pose.yaw)):
            raise ValueError("hold request must contain a finite clock and pose")
        if self.state not in (
            MissionState.TAKEOFF,
            MissionState.MISSION,
            MissionState.FOLLOWING,
            MissionState.RETURN_TO_HOLD,
            MissionState.WAIT_LAND_CLEARANCE,
            MissionState.RETURNING,
        ):
            return False
        self.hold_resume_state = self.state
        self.hold_target = pose
        self._transition(MissionState.HOLDING, now)
        return True

    def resume(self, now: float) -> bool:
        if not isfinite(now):
            raise ValueError("mission clock must be finite")
        if self.state != MissionState.HOLDING or self.hold_resume_state is None:
            return False
        destination = self.hold_resume_state
        self.hold_resume_state = None
        self.hold_target = None
        self._transition(destination, now)
        return True

    def abort(self, now: float, armed: bool, pose: PoseTarget, reason: str) -> None:
        """Stop a mission without ever converting an abort into a new flight path."""

        if self.terminal or self.state in (
            MissionState.FAILSAFE_LATCHED,
            MissionState.EMERGENCY_LAND,
        ):
            return
        if armed or self.arm_transaction_pending:
            self._enter_failsafe(now, pose, reason)
        else:
            self.reason = reason
            self._transition(MissionState.ABORTED, now)

    def latch_failsafe(self, now: float, pose: PoseTarget, reason: str) -> None:
        """Enter a non-recovering failsafe state.

        Recovery is deliberately not exposed; a new process and explicit
        authorization are required for another control attempt.
        """

        if self.terminal or self.state in (
            MissionState.FAILSAFE_LATCHED,
            MissionState.EMERGENCY_LAND,
        ):
            return
        self._enter_failsafe(now, pose, reason)

    def update(
        self,
        now: float,
        telemetry: Telemetry,
        critical_health_ok: bool,
        perception_health_ok: bool,
        command_now: Optional[float] = None,
        critical_health_reason: str = "",
    ) -> MissionOutput:
        if command_now is None:
            command_now = now
        if not isfinite(now) or not isfinite(command_now):
            raise ValueError("mission and command clocks must be finite")
        if not isinstance(critical_health_reason, str):
            raise ValueError("critical_health_reason must be a string")
        dt = 0.0
        if self.last_step_at is not None:
            dt = max(0.0, min(now - self.last_step_at, self.params.max_step_dt))
        self.last_step_at = now

        if self.state == MissionState.WAIT_READY:
            return self._output(None, None)

        if self.state in (MissionState.COMPLETE, MissionState.ABORTED):
            if telemetry.armed:
                terminal_reason = self.reason
                self._enter_failsafe(
                    now,
                    telemetry.pose,
                    "vehicle reported armed after the mission reached a terminal state"
                    + (f"; original terminal reason: {terminal_reason}" if terminal_reason else ""),
                )
            else:
                return self._output(None, None)

        if self.home is None and self.state not in (
            MissionState.FAILSAFE_LATCHED,
            MissionState.EMERGENCY_LAND,
        ):
            self.reason = "home pose was not initialized"
            self._transition(MissionState.ABORTED, now)
            return self._output(None, None)

        if self.state not in (
            MissionState.FAILSAFE_LATCHED,
            MissionState.EMERGENCY_LAND,
            MissionState.COMPLETE,
            MissionState.ABORTED,
        ) and (not telemetry.connected or not critical_health_ok):
            self.reason = (
                critical_health_reason.strip()
                or "critical state or pose telemetry became unavailable"
            )
            if (
                telemetry.armed
                or self.state in self._AIRBORNE_STATES
                or self.state == MissionState.ARM_ACK_HOLD
                or self.arm_transaction_pending
            ):
                self._enter_failsafe(now, telemetry.pose, self.reason)
            else:
                self._transition(MissionState.ABORTED, now)

        if (
            self.home is not None
            and (
                self.state in self._AIRBORNE_STATES
                or self.state == MissionState.ARM_ACK_HOLD
            )
            and self.state not in (MissionState.FAILSAFE_LATCHED, MissionState.EMERGENCY_LAND)
        ):
            horizontal_radius = hypot(
                telemetry.pose.x - self.home.x,
                telemetry.pose.y - self.home.y,
            )
            relative_altitude = telemetry.pose.z - self.home.z
            if (
                horizontal_radius > self.params.max_mission_radius + self.params.geofence_margin
                or relative_altitude > self.params.max_altitude + self.params.geofence_margin
                or relative_altitude < -self.params.geofence_margin
            ):
                self._enter_failsafe(now, telemetry.pose, "actual vehicle pose left the safety geofence")

        if self.state in (
            MissionState.PRESTREAM,
            MissionState.SET_OFFBOARD,
        ) and telemetry.armed:
            self._enter_failsafe(now, telemetry.pose, "vehicle armed before the ARMING state")

        if self.state == MissionState.ARMING and telemetry.armed:
            self._enter_failsafe(
                now,
                telemetry.pose,
                "vehicle armed before ARM publication was committed",
            )

        if self.state in (
            MissionState.PRESTREAM,
            MissionState.SET_OFFBOARD,
            MissionState.ARMING,
            MissionState.ARM_ACK_HOLD,
        ) and not perception_health_ok:
            self.reason = "camera preflight became unavailable"
            if (
                telemetry.armed
                or self.state == MissionState.ARM_ACK_HOLD
                or self.arm_transaction_pending
                or self.arm_transaction_acknowledged
            ):
                self._enter_failsafe(now, telemetry.pose, self.reason)
            else:
                self._transition(MissionState.ABORTED, now)

        if (
            telemetry.armed
            and self.state in (
                MissionState.LANDING,
                MissionState.LANDED_WAIT,
                MissionState.DISARMING,
            )
            and telemetry.landed is None
        ):
            self._enter_failsafe(now, telemetry.pose, "ExtendedState became unavailable during landing")

        if (
            telemetry.armed
            and self.state == MissionState.DISARMING
            and telemetry.landed is not True
        ):
            self._enter_failsafe(now, telemetry.pose, "ON_GROUND was lost before disarm")

        if (
            self.state in self._AIRBORNE_STATES
            and self.state not in (MissionState.FAILSAFE_LATCHED, MissionState.EMERGENCY_LAND)
            and not telemetry.armed
        ):
            self.reason = "vehicle disarmed unexpectedly while mission was airborne"
            self._transition(MissionState.ABORTED, now)

        if (
            self.state in (
                MissionState.TAKEOFF,
                MissionState.ARM_ACK_HOLD,
                MissionState.MISSION,
                MissionState.FOLLOWING,
                MissionState.HOLDING,
                MissionState.RETURN_TO_HOLD,
                MissionState.WAIT_LAND_CLEARANCE,
                MissionState.RETURNING,
                MissionState.LANDING,
            )
            and telemetry.mode.upper() != "OFFBOARD"
        ):
            self._enter_failsafe(now, telemetry.pose, "vehicle left OFFBOARD unexpectedly")

        if self.state == MissionState.PRESTREAM:
            if self._elapsed(now) >= self.params.prestream_duration:
                self._transition(MissionState.SET_OFFBOARD, now)

        elif self.state == MissionState.SET_OFFBOARD:
            if telemetry.mode.upper() == "OFFBOARD" and telemetry.ground_motion_stable:
                self._transition(MissionState.ARMING, now)
            elif self._elapsed(now) > self.params.mode_timeout:
                self.reason = (
                    "ground motion did not stabilize before arming"
                    if telemetry.mode.upper() == "OFFBOARD"
                    else "OFFBOARD mode was not confirmed before timeout"
                )
                self._transition(MissionState.ABORTED, now)

        elif self.state == MissionState.ARMING:
            if self._elapsed(now) > self.params.arm_timeout:
                self.reason = (
                    "ground motion became unstable before arming"
                    if not telemetry.ground_motion_stable
                    else "ARM command was not published before timeout"
                )
                self._transition(MissionState.ABORTED, now)

        elif self.state == MissionState.ARM_ACK_HOLD:
            first_observation = not self.arm_ack_hold_reported
            self.arm_ack_hold_reported = True
            timed_out = self._elapsed(now) > self.params.arm_timeout
            if telemetry.armed:
                self.arm_transaction_pending = False
                self.arm_transaction_acknowledged = True
            if timed_out:
                self._enter_failsafe(
                    now,
                    telemetry.pose,
                    (
                        "arming acknowledgement arrived after transaction timeout"
                        if telemetry.armed
                        else "arming acknowledgement transaction timed out"
                    ),
                )
            elif telemetry.armed and perception_health_ok and not first_observation:
                self._transition(MissionState.TAKEOFF, now)

        elif self.state == MissionState.TAKEOFF:
            target = self._takeoff_target()
            if self._reached_for(now, telemetry.pose, target, self.params.takeoff_hold):
                self._transition(MissionState.MISSION, now)
            elif self._progress_stalled(now, telemetry.pose, target):
                self.reason = "takeoff made no measurable progress"
                self._transition(MissionState.EMERGENCY_LAND, now)
            elif self._elapsed(now) > self.params.takeoff_timeout:
                self.reason = "takeoff target timeout"
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.MISSION:
            if not perception_health_ok:
                self._begin_safe_return(
                    now,
                    "camera stream became unavailable; returning safely",
                    telemetry.pose,
                )
            elif (
                self.params.follow_enabled
                and self.follow_target is not None
                and now - self.follow_target_stamp <= self.params.follow_stale_sec
            ):
                # Interrupt the route to shadow the confirmed dynamic mover.
                # The target pose has already passed the adapter safety gate;
                # the follow phase is time-bounded and returns to MISSION.
                self.follow_resume_index = self.waypoint_index
                self.follow_started_at = now
                if self.follow_deadline_at is None:
                    self.follow_deadline_at = now + self.params.follow_max_sec
                self.best_target_distance = None
                self.last_progress_at = None
                self._transition(MissionState.FOLLOWING, now)
            elif not self.params.waypoints or self.waypoint_index >= len(self.params.waypoints):
                self._finish_route(now)
            else:
                waypoint = self.params.waypoints[self.waypoint_index]
                target = self._absolute_waypoint(waypoint)
                if self._mission_waypoint_reached(
                    now, telemetry.pose, target, waypoint
                ):
                    self.waypoint_index += 1
                    self.reached_since = None
                    self.state_entered = now
                    # A new waypoint starts a new navigation leg.  Retaining
                    # the previous target's near-zero best distance makes the
                    # new, farther target unable to register progress.
                    self.best_target_distance = None
                    self.last_progress_at = None
                    if self.waypoint_index >= len(self.params.waypoints):
                        self._finish_route(now)
                elif self._progress_stalled(now, telemetry.pose, target):
                    self._begin_safe_return(
                        now,
                        "waypoint made no measurable progress; returning safely",
                        telemetry.pose,
                    )
                elif self._elapsed(now) > self.params.waypoint_timeout:
                    self._begin_safe_return(
                        now,
                        "waypoint timeout; returning safely",
                        telemetry.pose,
                    )

        elif self.state == MissionState.FOLLOWING:
            target = self.follow_target
            stale = (
                target is None
                or now - self.follow_target_stamp > self.params.follow_stale_sec
            )
            timed_out = (
                self.follow_deadline_at is not None
                and now >= self.follow_deadline_at
            )
            if not perception_health_ok:
                # Fall back to the route first: MISSION owns the audited fleet
                # return corridor, and an emergency path was never prepared
                # while following a mover off-route.
                self.follow_target = None
                self.follow_started_at = None
                self.follow_deadline_at = None
                self.waypoint_index = self.follow_resume_index
                self.best_target_distance = None
                self.last_progress_at = None
                self._transition(MissionState.MISSION, now)
            elif stale or timed_out:
                self.follow_target = None
                self.follow_started_at = None
                self.follow_deadline_at = None
                self.waypoint_index = self.follow_resume_index
                self.best_target_distance = None
                self.last_progress_at = None
                self._transition(MissionState.MISSION, now)
            elif target is not None and self._reached_for(
                now,
                telemetry.pose,
                self._follow_target_at_altitude(target, now),
                self.params.follow_hold,
            ):
                # Held over the mover; keep refreshing the waypoint progress
                # so the stall watchdog does not treat the follow hold as a
                # stuck waypoint.
                self.reached_since = now

        elif self.state == MissionState.RETURN_TO_HOLD:
            if not self.fleet_return_path:
                self._enter_failsafe(
                    now, telemetry.pose, "audited fleet return corridor disappeared"
                )
                target = telemetry.pose
            else:
                target = self.fleet_return_path[self.fleet_return_index]
            if self._return_path_point_reached(now, telemetry.pose, target):
                if self.fleet_return_index + 1 < len(self.fleet_return_path):
                    self.fleet_return_index += 1
                    self.reached_since = None
                    self.state_entered = now
                    self.best_target_distance = None
                    self.last_progress_at = None
                else:
                    self.landing_wait_target = target
                    self._transition(MissionState.WAIT_LAND_CLEARANCE, now)
            elif self._progress_stalled(now, telemetry.pose, target):
                self._enter_failsafe(
                    now,
                    telemetry.pose,
                    "fleet return corridor made no measurable progress",
                )
            elif self._elapsed(now) > self.params.return_timeout:
                self._enter_failsafe(
                    now, telemetry.pose, "fleet return corridor target timed out"
                )

        elif self.state == MissionState.WAIT_LAND_CLEARANCE:
            # Perception loss must not bypass fleet landing serialization.  The
            # flight-critical pose/state/watchdog path is checked separately.
            pass

        elif self.state == MissionState.HOLDING:
            if not perception_health_ok:
                if self.params.require_landing_clearance:
                    # A fleet collision HOLD outranks a non-flight-critical
                    # detector loss.  The manager will issue the coordinated
                    # RETURN directive after it observes the unhealthy status.
                    self.reason = "camera stream unavailable while fleet hold remains active"
                else:
                    self._begin_safe_return(
                        now,
                        "camera stream became unavailable while holding; returning safely",
                        telemetry.pose,
                    )

        elif self.state == MissionState.RETURNING:
            target = self._return_target()
            if self._reached_for(now, telemetry.pose, target, self.params.return_hold):
                self.landing_target_z = telemetry.pose.z
                self._transition(MissionState.LANDING, now)
            elif self._progress_stalled(now, telemetry.pose, target):
                self.reason = "return target made no measurable progress"
                self._transition(MissionState.EMERGENCY_LAND, now)
            elif self._elapsed(now) > self.params.return_timeout:
                self.reason = "return target timeout"
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.LANDING:
            if self.landing_target_z is None:
                self.landing_target_z = telemetry.pose.z
            self.landing_target_z = max(
                self.home.z,
                self.landing_target_z - self.params.landing_rate * dt,
            )
            landed = (
                hypot(telemetry.pose.x - self.home.x, telemetry.pose.y - self.home.y)
                <= self.params.position_tolerance
                and telemetry.pose.z <= self.home.z + self.params.landed_altitude_tolerance
            )
            if self._condition_for(now, landed, self.params.landed_hold):
                if telemetry.landed is True:
                    self._transition(MissionState.DISARMING, now)
                else:
                    self.reason = "low altitude reached; waiting for ExtendedState ON_GROUND"
                    self._transition(MissionState.LANDED_WAIT, now)
            elif self._elapsed(now) > self.params.landing_timeout:
                self.reason = "controlled landing timeout"
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.LANDED_WAIT:
            if not telemetry.armed:
                self._transition(MissionState.COMPLETE, now)
            elif telemetry.landed is True:
                self._transition(MissionState.DISARMING, now)
            elif self._elapsed(now) > self.params.landing_timeout:
                self.reason = "PX4 landing confirmation timeout"
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.DISARMING:
            if not telemetry.armed:
                self._transition(MissionState.COMPLETE, now)
            elif self._elapsed(now) > self.params.disarm_timeout:
                self.reason = "disarming was not confirmed before timeout"
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.FAILSAFE_LATCHED:
            if self.arm_transaction_pending and telemetry.armed:
                # A late ARM acknowledgement confirms that the timeout/health
                # failure really did cross the actuator boundary.  Restart the
                # bounded failsafe response window but never resume TAKEOFF.
                self.arm_transaction_pending = False
                self.arm_transaction_acknowledged = True
                self.state_entered = now
                self.failsafe_hover_sent = False
                self.failsafe_loiter_sent = False
            if self.arm_transaction_pending:
                # A current disarmed sample is not a rejection acknowledgement;
                # the queued ARM command can still take effect.  Stay latched
                # and keep the evidence stream open until the transaction is
                # resolved or the process is explicitly replaced.
                pass
            elif not telemetry.armed:
                self._transition(MissionState.ABORTED, now)
            elif self._elapsed(now) >= self.params.failsafe_land_delay:
                self._transition(MissionState.EMERGENCY_LAND, now)

        elif self.state == MissionState.EMERGENCY_LAND:
            if not telemetry.armed:
                self._transition(MissionState.ABORTED, now)

        target = self._target_for_state()
        command = self._command_for_state(now, command_now, telemetry)
        return self._output(target, command)

    def _target_for_state(self) -> Optional[PoseTarget]:
        if self.state == MissionState.FAILSAFE_LATCHED:
            # A terminal abort can precede home initialization.  If armed
            # feedback then arrives late, keep publishing the observed pose
            # captured by _enter_failsafe instead of discarding it merely
            # because no home pose exists.
            self.failsafe_target_sent = True
            return self.failsafe_target
        if self.home is None:
            return None
        if self.state in (
            MissionState.PRESTREAM,
            MissionState.SET_OFFBOARD,
            MissionState.ARMING,
        ):
            return self.home
        if self.state in (MissionState.ARM_ACK_HOLD, MissionState.TAKEOFF):
            # Stream the takeoff setpoint as soon as the one-shot ARM request
            # has been published.  PX4 only enters its takeoff ramp while its
            # land detector still reports landed.  Holding the home/ground
            # setpoint for the ARM acknowledgement can let estimator noise
            # clear that flag first, leaving an armed OFFBOARD vehicle with
            # nearly zero thrust indefinitely.
            return self._takeoff_target()
        if self.state == MissionState.MISSION and self.waypoint_index < len(self.params.waypoints):
            return self._absolute_waypoint(self.params.waypoints[self.waypoint_index])
        if self.state == MissionState.FOLLOWING and self.follow_target is not None:
            return self._follow_target_at_altitude(self.follow_target)
        if self.state == MissionState.RETURN_TO_HOLD and self.params.waypoints:
            if self.fleet_return_path:
                return self.fleet_return_path[self.fleet_return_index]
            return self._fleet_return_hold_target()
        if self.state == MissionState.WAIT_LAND_CLEARANCE and self.params.waypoints:
            return self.landing_wait_target or self._fleet_return_hold_target()
        if self.state == MissionState.HOLDING:
            return self.hold_target
        if self.state == MissionState.RETURNING:
            return self._return_target()
        if self.state in (MissionState.LANDING, MissionState.LANDED_WAIT, MissionState.DISARMING):
            z = self.home.z if self.landing_target_z is None else self.landing_target_z
            return PoseTarget(self.home.x, self.home.y, z, self.home.yaw)
        return None

    def _command_for_state(
        self,
        mission_now: float,
        command_now: float,
        telemetry: Telemetry,
    ) -> Optional[str]:
        command = None
        if self.state == MissionState.PRESTREAM and not self.prestream_hover_sent:
            command = "HOVER"
        elif self.state == MissionState.SET_OFFBOARD:
            command = "OFFBOARD"
        elif self.state == MissionState.ARMING and telemetry.ground_motion_stable:
            command = "ARM"
        elif self.state == MissionState.DISARMING:
            command = "DISARM"
        elif self.state == MissionState.LANDED_WAIT:
            # An OFFBOARD position setpoint at ground height can keep the PX4
            # land detector in IN_AIR indefinitely.  Hand the final touchdown
            # to PX4, but still require ExtendedState ON_GROUND before DISARM.
            if telemetry.mode.upper() != "AUTO.LAND":
                command = "AUTO.LAND"
        elif self.state == MissionState.FAILSAFE_LATCHED:
            if self.arm_transaction_pending and not telemetry.armed:
                command = None
            elif not self.failsafe_hover_sent:
                command = "HOVER"
            elif (
                self._elapsed(mission_now) >= self.params.command_retry_interval
                and not self.failsafe_loiter_sent
            ):
                command = "AUTO.LOITER"
        elif self.state == MissionState.EMERGENCY_LAND:
            if telemetry.armed and telemetry.mode.upper() != "AUTO.LAND":
                command = "AUTO.LAND"
        if command is None:
            return None
        persistent_emergency_command = (
            self.state == MissionState.EMERGENCY_LAND and command == "AUTO.LAND"
        )
        if (
            not persistent_emergency_command
            and self.command_attempts >= self.params.max_command_attempts
        ):
            return None
        if command_now - self.last_command_at < self.params.command_retry_interval:
            return None
        self.last_command_at = command_now
        self.command_attempts += 1
        if self.state == MissionState.FAILSAFE_LATCHED:
            if command == "HOVER":
                self.failsafe_hover_sent = True
            elif command == "AUTO.LOITER":
                self.failsafe_loiter_sent = True
        elif self.state == MissionState.PRESTREAM and command == "HOVER":
            self.prestream_hover_sent = True
        return command

    def _takeoff_target(self) -> PoseTarget:
        assert self.home is not None
        return PoseTarget(
            self.home.x,
            self.home.y,
            self.home.z + self.params.takeoff_altitude,
            self.home.yaw,
        )

    def _return_target(self) -> PoseTarget:
        assert self.home is not None
        return PoseTarget(
            self.home.x,
            self.home.y,
            self.home.z + self.params.return_altitude,
            self.home.yaw,
        )

    def _follow_target_at_altitude(
        self, target: PoseTarget, now: Optional[float] = None
    ) -> PoseTarget:
        """Predict a mover briefly and descend only after stable contact."""
        stamp = self.last_step_at if now is None else now
        prediction_dt = (
            0.0 if stamp is None else max(
                0.0,
                min(self.params.follow_stale_sec,
                    float(stamp) - self.follow_target_stamp),
            )
        )
        elapsed = (
            0.0 if self.follow_started_at is None or stamp is None
            else max(0.0, float(stamp) - self.follow_started_at)
        )
        altitude = (
            self.params.follow_cruise_altitude
            if elapsed < self.params.follow_descend_after_sec
            else self.params.follow_altitude
        )
        return PoseTarget(
            target.x + self.follow_velocity_xy[0] * prediction_dt,
            target.y + self.follow_velocity_xy[1] * prediction_dt,
            self.home.z + altitude if self.home is not None else altitude,
            target.yaw,
        )

    def _fleet_return_hold_target(self) -> PoseTarget:
        if not self.params.waypoints:
            raise RuntimeError("fleet return hold requires an audited route")
        return self._absolute_waypoint(self.params.waypoints[-1])

    def _absolute_waypoint(self, waypoint: Waypoint) -> PoseTarget:
        assert self.home is not None
        if self.params.waypoints_relative:
            return PoseTarget(
                self.home.x + waypoint.x,
                self.home.y + waypoint.y,
                self.home.z + waypoint.z,
                waypoint.yaw,
            )
        return PoseTarget(waypoint.x, waypoint.y, waypoint.z, waypoint.yaw)

    def _reached_for(self, now: float, pose: PoseTarget, target: PoseTarget, hold: float) -> bool:
        horizontal_ok = hypot(pose.x - target.x, pose.y - target.y) <= self.params.position_tolerance
        altitude_ok = abs(pose.z - target.z) <= self.params.altitude_tolerance
        yaw_error = abs(atan2(sin(pose.yaw - target.yaw), cos(pose.yaw - target.yaw)))
        yaw_ok = yaw_error <= self.params.yaw_tolerance
        return self._condition_for(now, horizontal_ok and altitude_ok and yaw_ok, hold)

    def _mission_waypoint_reached(
        self,
        now: float,
        pose: PoseTarget,
        target: PoseTarget,
        waypoint: Waypoint,
    ) -> bool:
        """Accept an intermediate straight-line point without forcing a stop.

        Turns, requested holds, and the final waypoint retain the strict
        position/altitude/yaw dwell contract.  Only a zero-hold waypoint whose
        following leg has the same audited yaw may use the larger acceptance
        radius.  The next published setpoint is still the next resampled route
        point, so the adapter's independent 60 metre command-jump guard remains
        authoritative.
        """

        if (
            self.params.fly_through_radius <= self.params.position_tolerance
            or waypoint.hold > 0.0
            or self.waypoint_index + 1 >= len(self.params.waypoints)
        ):
            return self._reached_for(now, pose, target, waypoint.hold)

        next_waypoint = self.params.waypoints[self.waypoint_index + 1]
        heading_change = abs(
            atan2(
                sin(next_waypoint.yaw - waypoint.yaw),
                cos(next_waypoint.yaw - waypoint.yaw),
            )
        )
        radius = self.params.fly_through_radius
        if heading_change > 0.05:
            radius = self.params.corner_fly_through_radius
            if radius <= self.params.position_tolerance:
                return self._reached_for(now, pose, target, waypoint.hold)

        horizontal_ok = (
            hypot(pose.x - target.x, pose.y - target.y)
            <= radius
        )
        altitude_ok = abs(pose.z - target.z) <= self.params.altitude_tolerance
        yaw_error = abs(
            atan2(sin(pose.yaw - target.yaw), cos(pose.yaw - target.yaw))
        )
        yaw_ok = yaw_error <= self.params.yaw_tolerance
        if horizontal_ok and altitude_ok and yaw_ok:
            self.reached_since = None
            return True
        return False

    def _return_path_point_reached(
        self, now: float, pose: PoseTarget, target: PoseTarget
    ) -> bool:
        """Fly through straight recovery points, but stop at turns and hold."""

        # The first corridor point is the observed pose at the instant the
        # RETURN directive arrived.  It must be published and held before the
        # index advances; otherwise a vehicle already inside the fly-through
        # radius skips straight to point one and the command sanitizer compares
        # the stale route setpoint with the second corridor point (a 73 m false
        # jump in the 20260814 smoke).
        if self.fleet_return_index == 0:
            return self._reached_for(
                now, pose, target, self.params.return_hold
            )
        if (
            self.params.fly_through_radius <= self.params.position_tolerance
            or self.fleet_return_index + 1 >= len(self.fleet_return_path)
        ):
            return self._reached_for(
                now, pose, target, self.params.return_hold
            )
        next_target = self.fleet_return_path[self.fleet_return_index + 1]
        heading_change = abs(
            atan2(
                sin(next_target.yaw - target.yaw),
                cos(next_target.yaw - target.yaw),
            )
        )
        if heading_change > 0.05:
            return self._reached_for(
                now, pose, target, self.params.return_hold
            )
        horizontal_ok = (
            hypot(pose.x - target.x, pose.y - target.y)
            <= self.params.fly_through_radius
        )
        altitude_ok = abs(pose.z - target.z) <= self.params.altitude_tolerance
        yaw_error = abs(
            atan2(sin(pose.yaw - target.yaw), cos(pose.yaw - target.yaw))
        )
        if horizontal_ok and altitude_ok and yaw_error <= self.params.yaw_tolerance:
            self.reached_since = None
            return True
        return False

    @staticmethod
    def _target_distance(pose: PoseTarget, target: PoseTarget) -> float:
        return sqrt(
            (pose.x - target.x) ** 2
            + (pose.y - target.y) ** 2
            + (pose.z - target.z) ** 2
        )

    def _progress_stalled(self, now: float, pose: PoseTarget, target: PoseTarget) -> bool:
        """Detect a commanded leg that is no longer reducing position error.

        The timer uses the same caller-provided mission clock as all normal
        navigation timeouts.  Wall-clock liveness remains the ROS adapter's
        responsibility, so low Gazebo real-time factor cannot create a false
        stall.
        """

        distance = self._target_distance(pose, target)
        if self.best_target_distance is None or self.last_progress_at is None:
            self.best_target_distance = distance
            self.last_progress_at = now
            return False
        if distance <= self.best_target_distance - self.params.progress_min_delta:
            self.best_target_distance = distance
            self.last_progress_at = now
            return False
        return now - self.last_progress_at > self.params.progress_timeout

    def _condition_for(self, now: float, condition: bool, hold: float) -> bool:
        if not condition:
            self.reached_since = None
            return False
        if self.reached_since is None:
            self.reached_since = now
        return now - self.reached_since >= hold

    def _elapsed(self, now: float) -> float:
        return now - self.state_entered

    def _transition(self, state: MissionState, now: float) -> None:
        self.state = state
        self.state_entered = now
        self.reached_since = None
        self.last_command_at = float("-inf")
        self.command_attempts = 0
        self.best_target_distance = None
        self.last_progress_at = None

    def _finish_route(self, now: float) -> None:
        if self.params.require_landing_clearance and not self.landing_clearance_granted:
            self.landing_wait_target = self._fleet_return_hold_target()
            self._transition(MissionState.WAIT_LAND_CLEARANCE, now)
        else:
            self._transition(MissionState.RETURNING, now)

    def _begin_safe_return(
        self, now: float, reason: str, pose: PoseTarget
    ) -> None:
        self.reason = reason
        if self.params.require_landing_clearance and self.params.waypoints:
            if (
                not self.fleet_return_path
                or self._target_distance(pose, self.fleet_return_path[0]) > 1e-3
            ):
                self._enter_failsafe(
                    now,
                    pose,
                    reason + "; audited fleet return corridor is unavailable",
                )
                return
            self.landing_wait_target = None
            self._transition(MissionState.RETURN_TO_HOLD, now)
        else:
            self._transition(MissionState.RETURNING, now)

    @staticmethod
    def _target_distance(first: PoseTarget, second: PoseTarget) -> float:
        return sqrt(
            (first.x - second.x) ** 2
            + (first.y - second.y) ** 2
            + (first.z - second.z) ** 2
        )

    def _enter_failsafe(self, now: float, pose: PoseTarget, reason: str) -> None:
        self.reason = reason
        self.failsafe_target = pose
        self.failsafe_target_sent = False
        self.failsafe_hover_sent = False
        self.failsafe_loiter_sent = False
        self._transition(MissionState.FAILSAFE_LATCHED, now)

    def _output(
        self,
        target: Optional[PoseTarget],
        command: Optional[str],
    ) -> MissionOutput:
        return MissionOutput(
            state=self.state,
            target=target,
            command=command,
            waypoint_index=self.waypoint_index,
            reason=self.reason,
        )


def waypoints_from_dicts(items: Sequence[dict]) -> Tuple[Waypoint, ...]:
    """Convert ROS/YAML waypoint dictionaries to immutable waypoints."""

    return tuple(
        Waypoint(
            x=float(item["x"]),
            y=float(item["y"]),
            z=float(item["z"]),
            yaw=float(item.get("yaw", 0.0)),
            hold=float(item.get("hold", 1.0)),
        )
        for item in items
    )
