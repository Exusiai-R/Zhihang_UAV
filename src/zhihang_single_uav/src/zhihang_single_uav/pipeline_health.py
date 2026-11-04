"""ROS-independent aggregation for the single-UAV perception pipeline.

The safety decision is based only on three explicit readiness heartbeats.  The
JSON status streams are optional observability inputs and can never turn a
failed readiness heartbeat into a healthy result.
"""

from dataclasses import dataclass
import json
import math
import threading
from typing import Dict, FrozenSet, Mapping, Optional, Tuple

from .health_gate import DependencyHealthGate, HealthGateSnapshot


DEPENDENCIES: Tuple[str, ...] = ("runtime", "localizer", "fusion")

MISSION_STATES: FrozenSet[str] = frozenset(
    {
        "WAIT_READY",
        # Adapter-only observable state: the deterministic controller remains
        # in PRESTREAM/SET_OFFBOARD while all actuator progression is frozen.
        # It is valid mission liveness, but deliberately not an in-flight
        # state and therefore receives no airborne dependency grace.
        "PREARM_HOLD",
        "PRESTREAM",
        "SET_OFFBOARD",
        "ARMING",
        "ARM_ACK_HOLD",
        "TAKEOFF",
        "MISSION",
        # Reactive second-look / mover shadowing is an ordinary airborne
        # mission phase.  Omitting it creates a circular false failure:
        # pipeline health reports an unknown mission state, which the mission
        # controller then interprets as camera loss and aborts the follow.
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
        "COMPLETE",
        "ABORTED",
    }
)

DEFAULT_IN_FLIGHT_STATES: FrozenSet[str] = frozenset(
    {
        # ARM has crossed the actuator boundary even if MAVROS State still
        # reports disarmed.  Treat the acknowledgement window as in-flight so
        # a brief dependency pulse can recover without a preflight-stability
        # deadlock.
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
)


def parse_mission_state(payload: str) -> str:
    """Return a normalized mission state from a plain token or JSON object.

    JSON publishers may use either ``state`` or ``mission_state``.  Ambiguous,
    malformed, and non-string payloads are rejected instead of guessed.
    """

    if not isinstance(payload, str):
        raise ValueError("mission-state payload must be a string")
    text = payload.strip()
    if not text:
        raise ValueError("mission-state payload is empty")
    if text.startswith("{"):
        try:
            decoded = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise ValueError("mission-state JSON is malformed") from exc
        if not isinstance(decoded, dict):
            raise ValueError("mission-state JSON must be an object")
        candidates = [decoded.get(key) for key in ("state", "mission_state")]
        candidates = [item for item in candidates if item is not None]
        if len(candidates) != 1 or not isinstance(candidates[0], str):
            raise ValueError(
                "mission-state JSON must contain exactly one string state field"
            )
        text = candidates[0].strip()
    state = text.upper()
    if state not in MISSION_STATES:
        raise ValueError("unknown mission state {!r}".format(text))
    return state


def _safe_metric(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return -1.0
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        return -1.0
    return result


@dataclass(frozen=True)
class PipelineHealthReport:
    """One fail-closed aggregate suitable for conversion to a ROS message."""

    healthy: bool
    state: str
    in_flight: bool
    mission_state: str
    mission_source_reason: str
    gate: HealthGateSnapshot
    dependency_reasons: Mapping[str, str]
    detector_output_age_sec: float
    localization_batch_age_sec: float
    pose_gap_ms: float
    reason_json: str


class PipelineHealthAggregator:
    """Thread-safe readiness, mission-phase, and diagnostic aggregation."""

    def __init__(
        self,
        freshness_timeout_sec: float,
        preflight_stable_sec: float,
        flight_grace_sec: float,
        mission_timeout_sec: float,
        in_flight_states=DEFAULT_IN_FLIGHT_STATES,
    ) -> None:
        if (
            isinstance(mission_timeout_sec, bool)
            or not isinstance(mission_timeout_sec, (int, float))
            or not math.isfinite(float(mission_timeout_sec))
            or float(mission_timeout_sec) <= 0.0
        ):
            raise ValueError("mission_timeout_sec must be positive and finite")
        states = frozenset(in_flight_states)
        if not states or not states.issubset(MISSION_STATES):
            raise ValueError("in_flight_states must be a non-empty mission-state subset")

        self.gate = DependencyHealthGate(
            DEPENDENCIES,
            freshness_timeout_sec=freshness_timeout_sec,
            preflight_stable_sec=preflight_stable_sec,
            flight_grace_sec=flight_grace_sec,
        )
        self.mission_timeout_sec = float(mission_timeout_sec)
        self.in_flight_states = states
        self._mission_state = ""
        self._mission_received_at: Optional[float] = None
        self._mission_error = ""
        self._metrics: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _validate_now(now: float) -> float:
        if (
            isinstance(now, bool)
            or not isinstance(now, (int, float))
            or not math.isfinite(float(now))
            or float(now) < 0.0
        ):
            raise ValueError("wall time must be finite and non-negative")
        return float(now)

    def observe_dependency(self, name: str, ready: bool, now: float) -> None:
        with self._lock:
            self.gate.observe(name, ready, self._validate_now(now))

    def observe_mission(self, payload: str, now: float) -> None:
        with self._lock:
            received_at = self._validate_now(now)
            self._mission_received_at = received_at
            try:
                self._mission_state = parse_mission_state(payload)
                self._mission_error = ""
            except ValueError as exc:
                self._mission_state = ""
                self._mission_error = str(exc)

    def observe_status(self, dependency: str, payload: str, now: float) -> None:
        """Extract optional metrics; malformed status never changes readiness."""

        if dependency not in DEPENDENCIES:
            raise ValueError("unknown status dependency {!r}".format(dependency))
        received_at = self._validate_now(now)
        try:
            decoded = json.loads(payload)
        except (TypeError, ValueError):
            return
        if not isinstance(decoded, dict):
            return

        candidates = {}
        if dependency == "runtime":
            candidates["detector_output_age_sec"] = decoded.get("output_age_sec")
        elif dependency == "localizer":
            candidates["pose_gap_ms"] = decoded.get("last_pose_match_gap_ms")
        elif dependency == "fusion":
            candidates["localization_batch_age_sec"] = decoded.get(
                "last_batch_age_sec"
            )
        with self._lock:
            for name, value in candidates.items():
                metric = _safe_metric(value)
                if metric >= 0.0:
                    self._metrics[name] = (metric, received_at)

    @staticmethod
    def _dependency_reason(item) -> str:
        if item.received_at is None:
            return "missing"
        if not item.ready:
            return "not_ready"
        if not item.fresh:
            return "stale"
        return "ready"

    def _metric(self, name: str, now: float) -> float:
        record = self._metrics.get(name)
        if record is None:
            return -1.0
        value, received_at = record
        if now - received_at > self.gate.freshness_timeout_sec:
            return -1.0
        return value

    def snapshot(self, now: float) -> PipelineHealthReport:
        with self._lock:
            wall_time = self._validate_now(now)
            if self._mission_received_at is None:
                mission_reason = "missing"
                mission_valid = False
            elif self._mission_error:
                mission_reason = "invalid: " + self._mission_error
                mission_valid = False
            elif wall_time - self._mission_received_at > self.mission_timeout_sec:
                mission_reason = "stale"
                mission_valid = False
            else:
                mission_reason = "ready"
                mission_valid = True

            in_flight = bool(
                mission_valid and self._mission_state in self.in_flight_states
            )
            gate = self.gate.snapshot(wall_time, in_flight=in_flight)
            dependency_reasons = {
                item.name: self._dependency_reason(item)
                for item in gate.dependencies
            }
            healthy = bool(mission_valid and gate.healthy)
            if not healthy:
                state = "LOST"
            elif gate.in_grace:
                state = "DEGRADED"
            else:
                state = "READY"

            reason_payload = {
                "aggregate": gate.reason,
                "dependencies": dependency_reasons,
                "faulted": gate.faulted,
                "in_flight": in_flight,
                "mission_source": mission_reason,
                "mission_state": self._mission_state or "UNKNOWN",
                "state": state,
            }
            return PipelineHealthReport(
                healthy=healthy,
                state=state,
                in_flight=in_flight,
                mission_state=self._mission_state or "UNKNOWN",
                mission_source_reason=mission_reason,
                gate=gate,
                dependency_reasons=dependency_reasons,
                detector_output_age_sec=self._metric(
                    "detector_output_age_sec", wall_time
                ),
                localization_batch_age_sec=self._metric(
                    "localization_batch_age_sec", wall_time
                ),
                pose_gap_ms=self._metric("pose_gap_ms", wall_time),
                reason_json=json.dumps(
                    reason_payload, sort_keys=True, separators=(",", ":")
                ),
            )
