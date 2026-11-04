"""ROS-independent latching watchdog for the single-UAV mission process."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import Optional


class WatchdogPhase(str, Enum):
    MONITORING = "MONITORING"
    TRIPPED_LOITER = "TRIPPED_LOITER"
    TRIPPED_LAND = "TRIPPED_LAND"
    TERMINAL = "TERMINAL"


@dataclass(frozen=True)
class WatchdogOutput:
    phase: WatchdogPhase
    action: Optional[str]
    tripped: bool
    reason: str


class SafetyWatchdog:
    ACTIVE_STATES = {
        "PRESTREAM",
        "SET_OFFBOARD",
        "ARMING",
        "ARM_ACK_HOLD",
        "TAKEOFF",
        "MISSION",
        "FOLLOWING",
        "HOLDING",
        "RETURN_TO_HOLD",
        "WAIT_LAND_CLEARANCE",
        "RETURNING",
        "LANDING",
        "LANDED_WAIT",
        "DISARMING",
        "FAILSAFE_LATCHED",
        "EMERGENCY_LAND",
    }
    FAILSAFE_STATES = {"FAILSAFE_LATCHED", "EMERGENCY_LAND"}

    def __init__(
        self,
        heartbeat_timeout: float = 1.0,
        land_delay: float = 5.0,
        retry_interval: float = 1.0,
    ) -> None:
        values = (heartbeat_timeout, land_delay, retry_interval)
        if not all(isfinite(value) and value > 0.0 for value in values):
            raise ValueError("watchdog timing parameters must be positive and finite")
        self.heartbeat_timeout = heartbeat_timeout
        self.land_delay = land_delay
        self.retry_interval = retry_interval
        self.phase = WatchdogPhase.MONITORING
        self.last_heartbeat_at: Optional[float] = None
        self.last_mission_state = ""
        self.ever_active = False
        self.tripped_at: Optional[float] = None
        self.last_action_at = float("-inf")
        self.reason = ""

    @property
    def tripped(self) -> bool:
        return self.phase != WatchdogPhase.MONITORING

    def observe_heartbeat(self, now: float, mission_state: str) -> None:
        if not isfinite(now):
            raise ValueError("heartbeat receipt time must be finite")
        self.last_heartbeat_at = now
        self.last_mission_state = mission_state
        if mission_state in self.ACTIVE_STATES:
            self.ever_active = True

    def update(
        self,
        now: float,
        armed: Optional[bool],
        mode: str,
        telemetry_healthy: bool = True,
    ) -> WatchdogOutput:
        if not isfinite(now):
            raise ValueError("watchdog update time must be finite")

        if self.phase == WatchdogPhase.MONITORING:
            heartbeat_stale = (
                self.last_heartbeat_at is not None
                and now - self.last_heartbeat_at > self.heartbeat_timeout
            )
            terminal_but_armed = (
                self.ever_active
                and armed is True
                and self.last_mission_state in {"COMPLETE", "ABORTED"}
            )
            explicit_failsafe = self.last_mission_state in self.FAILSAFE_STATES
            telemetry_lost = self.ever_active and not telemetry_healthy
            if (
                terminal_but_armed
                or explicit_failsafe
                or telemetry_lost
                or (self.ever_active and heartbeat_stale)
            ):
                self.phase = (
                    WatchdogPhase.TRIPPED_LAND
                    if self.last_mission_state == "EMERGENCY_LAND"
                    else WatchdogPhase.TRIPPED_LOITER
                )
                self.tripped_at = now
                if terminal_but_armed:
                    self.reason = "vehicle remained armed after a terminal mission state"
                elif explicit_failsafe:
                    self.reason = "mission entered an explicit failsafe state"
                elif telemetry_lost:
                    self.reason = "vehicle telemetry became unavailable during an active mission"
                else:
                    self.reason = "mission heartbeat timed out after an active state"

        if self.phase == WatchdogPhase.MONITORING:
            return self._output(None)

        if armed is False:
            self.phase = WatchdogPhase.TERMINAL
            return self._output(None)

        if self.phase == WatchdogPhase.TERMINAL:
            self.phase = WatchdogPhase.TRIPPED_LAND

        assert self.tripped_at is not None
        if now - self.tripped_at >= self.land_delay:
            self.phase = WatchdogPhase.TRIPPED_LAND

        desired = None
        if self.phase == WatchdogPhase.TRIPPED_LOITER:
            desired = "AUTO.LOITER"
        elif self.phase == WatchdogPhase.TRIPPED_LAND:
            desired = "AUTO.LAND"

        action = None
        if (
            desired is not None
            and mode.upper() != desired
            and now - self.last_action_at >= self.retry_interval
        ):
            self.last_action_at = now
            action = desired
        return self._output(action)

    def _output(self, action: Optional[str]) -> WatchdogOutput:
        return WatchdogOutput(self.phase, action, self.tripped, self.reason)
