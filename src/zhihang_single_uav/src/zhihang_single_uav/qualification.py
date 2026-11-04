"""Fail-closed qualification checks for recorded single-UAV missions.

The evaluator is deliberately ROS-independent.  It consumes the immutable
JSON payloads written by :mod:`zhihang_single_uav.flight_recorder` and turns a
flight into a reproducible pass/fail decision.  Missing fields are failures;
qualification must never be inferred from a truncated console log.
"""

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple


_FORBIDDEN_STATES = frozenset(("FAILSAFE_LATCHED", "EMERGENCY_LAND", "ABORTED"))
_NOMINAL_ORDER = (
    "PRESTREAM",
    "SET_OFFBOARD",
    "ARMING",
    "ARM_ACK_HOLD",
    "TAKEOFF",
    "MISSION",
    "RETURNING",
    "LANDING",
    "DISARMING",
    "COMPLETE",
)


@dataclass(frozen=True)
class QualificationLimits:
    """Timing and coverage limits for one qualification profile."""

    loop_p95_ms: float = 120.0
    loop_max_ms: float = 500.0
    setpoint_p95_ms: float = 120.0
    setpoint_max_ms: float = 500.0
    minimum_loop_samples: int = 20
    minimum_setpoint_samples: int = 20
    require_mission_state: bool = True
    allow_historical_v1: bool = False

    def __post_init__(self) -> None:
        numeric = (
            self.loop_p95_ms,
            self.loop_max_ms,
            self.setpoint_p95_ms,
            self.setpoint_max_ms,
        )
        if any(isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0.0
               for value in numeric):
            raise ValueError("qualification timing limits must be positive and finite")
        if self.loop_max_ms < self.loop_p95_ms:
            raise ValueError("loop_max_ms must not be below loop_p95_ms")
        if self.setpoint_max_ms < self.setpoint_p95_ms:
            raise ValueError("setpoint_max_ms must not be below setpoint_p95_ms")
        if self.minimum_loop_samples < 1 or self.minimum_setpoint_samples < 1:
            raise ValueError("qualification sample minima must be positive")
        if type(self.require_mission_state) is not bool:
            raise ValueError("require_mission_state must be boolean")
        if type(self.allow_historical_v1) is not bool:
            raise ValueError("allow_historical_v1 must be boolean")


@dataclass(frozen=True)
class QualificationResult:
    passed: bool
    run_id: str
    transition_states: Tuple[str, ...]
    failures: Tuple[str, ...]
    warnings: Tuple[str, ...]


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _timing_failures(
    label: str,
    payload: Any,
    minimum_samples: int,
    p95_limit: float,
    max_limit: float,
) -> Tuple[str, ...]:
    if not isinstance(payload, Mapping):
        return ("{} timing summary is missing".format(label),)
    failures = []
    count = payload.get("count")
    p95 = payload.get("p95_ms")
    maximum = payload.get("max_ms")
    if isinstance(count, bool) or not isinstance(count, int) or count < minimum_samples:
        failures.append(
            "{} sample count {} is below {}".format(label, count, minimum_samples)
        )
    if not _finite_number(p95):
        failures.append("{} P95 is missing or non-finite".format(label))
    elif float(p95) > p95_limit:
        failures.append(
            "{} P95 {:.3f} ms exceeds {:.3f} ms".format(label, float(p95), p95_limit)
        )
    if not _finite_number(maximum):
        failures.append("{} maximum is missing or non-finite".format(label))
    elif float(maximum) > max_limit:
        failures.append(
            "{} maximum {:.3f} ms exceeds {:.3f} ms".format(
                label, float(maximum), max_limit
            )
        )
    return tuple(failures)


def _is_subsequence(required: Sequence[str], observed: Sequence[str]) -> bool:
    cursor = iter(observed)
    return all(any(item == expected for item in cursor) for expected in required)


def evaluate_qualification(
    summary: Mapping[str, Any],
    events: Iterable[Mapping[str, Any]],
    limits: Optional[QualificationLimits] = None,
) -> QualificationResult:
    """Evaluate one recorder run without accepting incomplete evidence."""

    limits = limits or QualificationLimits()
    failures = []
    warnings = []
    if not isinstance(summary, Mapping):
        raise ValueError("summary must be a mapping")
    rows = tuple(events)
    if any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("every event must be a mapping")

    run_id = summary.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        failures.append("terminal summary has no valid run_id")
        run_id = ""
    schema_version = summary.get("schema_version")
    if schema_version not in (1, 2):
        failures.append("terminal summary schema_version is unsupported")
    elif schema_version == 1 and not limits.allow_historical_v1:
        failures.append("schema v1 evidence is historical and cannot qualify current code")
    if summary.get("event_type") != "terminal_summary":
        failures.append("terminal summary event_type is invalid")
    if summary.get("state") != "COMPLETE":
        failures.append("terminal state is not COMPLETE")
    if summary.get("armed") is not False:
        failures.append("terminal armed flag is not false")
    if summary.get("landed") is not True:
        failures.append("terminal landed flag is not true")

    sequences = []
    sim_times = []
    transition_states = []
    for index, row in enumerate(rows):
        if row.get("schema_version") != schema_version:
            failures.append("event {} schema_version disagrees with summary".format(index))
        if row.get("run_id") != run_id:
            failures.append("event {} belongs to a different run".format(index))
        sequence = row.get("sequence")
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            failures.append("event {} has no integer sequence".format(index))
        else:
            sequences.append(sequence)
        sim_time = row.get("sim_time")
        if not _finite_number(sim_time):
            failures.append("event {} has no finite simulation time".format(index))
        else:
            sim_times.append(float(sim_time))
        state = row.get("state")
        if state in _FORBIDDEN_STATES:
            failures.append("forbidden mission state was recorded: {}".format(state))
        if row.get("disposition") == "reject":
            failures.append("an actuator command was rejected")
        if row.get("event_type") == "transition" and isinstance(state, str):
            transition_states.append(state)

    if not rows:
        failures.append("flight event stream is empty")
    if sequences and any(b <= a for a, b in zip(sequences, sequences[1:])):
        failures.append("event sequence is not strictly increasing")
    if sim_times and any(b < a for a, b in zip(sim_times, sim_times[1:])):
        failures.append("event simulation time moved backwards")

    required = _NOMINAL_ORDER
    if not limits.require_mission_state:
        required = tuple(state for state in required if state != "MISSION")
    if not _is_subsequence(required, transition_states):
        failures.append(
            "nominal transition sequence is incomplete: observed {}".format(
                ",".join(transition_states) or "none"
            )
        )

    extra = summary.get("extra")
    if not isinstance(extra, Mapping):
        failures.append("terminal summary extra payload is missing")
        extra = {}
    waypoint_index = extra.get("waypoint_index")
    waypoint_count = extra.get("waypoint_count")
    if limits.require_mission_state and (
        isinstance(waypoint_index, bool)
        or not isinstance(waypoint_index, int)
        or isinstance(waypoint_count, bool)
        or not isinstance(waypoint_count, int)
        or waypoint_count < 1
        or waypoint_index != waypoint_count
    ):
        failures.append("not every configured waypoint was completed")
    if schema_version == 2:
        statistics = extra.get("interval_statistics")
        if not isinstance(statistics, Mapping):
            failures.append("schema v2 interval_statistics payload is missing")
            statistics = {}
        if statistics.get("valid") is not True:
            failures.append("interval statistics are invalid or overflowed")
        if statistics.get("method") != "streaming_fixed_histogram_upper_bound_v1":
            failures.append("interval statistics method is unsupported")
        bin_width_ms = statistics.get("bin_width_ms")
        if (
            not _finite_number(bin_width_ms)
            or float(bin_width_ms) <= 0.0
            or float(bin_width_ms) > 0.1
        ):
            failures.append("interval histogram bin width is missing or too coarse")
        max_tracked_ms = statistics.get("max_tracked_ms")
        if (
            not _finite_number(max_tracked_ms)
            or float(max_tracked_ms)
            < max(limits.loop_max_ms, limits.setpoint_max_ms)
        ):
            failures.append("interval histogram tracked range is below qualification limits")
        rejected_samples = statistics.get("rejected_samples")
        if (
            isinstance(rejected_samples, bool)
            or not isinstance(rejected_samples, int)
            or rejected_samples != 0
        ):
            failures.append("interval statistics rejected_samples is not zero")
        if statistics.get("overflowed_series") not in ([], ()):
            failures.append("one or more interval series overflowed")
        armed_statistics = statistics.get("armed")
        full_statistics = statistics.get("full")
        if not isinstance(armed_statistics, Mapping):
            armed_statistics = {}
        if not isinstance(full_statistics, Mapping):
            full_statistics = {}
        loop_payload = armed_statistics.get("loop")
        setpoint_payload = armed_statistics.get("setpoint")
        full_loop = full_statistics.get("loop")
        full_setpoint = full_statistics.get("setpoint")
        for label, payload in (("full control loop", full_loop), ("full setpoint", full_setpoint)):
            if isinstance(payload, Mapping):
                maximum = payload.get("max_ms")
                if _finite_number(maximum) and float(maximum) > 500.0:
                    warnings.append("{} startup maximum {:.3f} ms exceeded 500 ms".format(label, float(maximum)))
    else:
        loop_payload = extra.get("loop_intervals")
        setpoint_payload = extra.get("setpoint_intervals")
        if limits.allow_historical_v1:
            warnings.append("schema v1 uses truncated full-run timings and is historical only")

    failures.extend(_timing_failures(
        "armed control loop", loop_payload, limits.minimum_loop_samples,
        limits.loop_p95_ms, limits.loop_max_ms,
    ))
    failures.extend(_timing_failures(
        "armed setpoint", setpoint_payload, limits.minimum_setpoint_samples,
        limits.setpoint_p95_ms, limits.setpoint_max_ms,
    ))

    recorder = summary.get("recorder")
    if not isinstance(recorder, Mapping):
        failures.append("recorder counters are missing")
    else:
        for key in ("dropped_events", "write_errors"):
            value = recorder.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value != 0:
                failures.append("recorder {} is not zero".format(key))
        if recorder.get("last_error") not in ("", None):
            warnings.append("recorder reported: {}".format(recorder.get("last_error")))

    return QualificationResult(
        passed=not failures,
        run_id=run_id,
        transition_states=tuple(transition_states),
        failures=tuple(dict.fromkeys(failures)),
        warnings=tuple(dict.fromkeys(warnings)),
    )
