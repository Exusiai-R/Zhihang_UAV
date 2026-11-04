"""Wall-clock, ROS-independent continuous ground-proof logic.

The qualification runner must not tear down the control stack on the strength
of one snapshot.  This module keeps only the newest receive-time sample from
each safety topic and proves that all evidence stayed coherent and safe for a
continuous wall-clock interval.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class GroundProofResult:
    """Immutable result returned by :meth:`ContinuousGroundProof.evaluate`."""

    passed: bool
    safe_now: bool
    stable_for_sec: float
    diagnostics: Dict[str, Any]


@dataclass
class _Sample:
    received_at: float
    value: Dict[str, Any]


class ContinuousGroundProof:
    """Accumulate coherent ground evidence using monotonic receive times.

    ``require_terminal`` is fixed for the life of an instance so every topic
    callback can immediately invalidate an in-progress proof.  This prevents a
    short unsafe update from being hidden between two polling iterations.
    """

    TERMINAL_STATES = frozenset(("COMPLETE", "ABORTED"))
    LANDED_STATE_ON_GROUND = 1

    def __init__(
        self,
        *,
        require_terminal: bool,
        state_max_age_sec: float = 6.0,
        extended_max_age_sec: float = 4.0,
        status_max_age_sec: float = 2.5,
        max_span_sec: float = 6.0,
        stable_sec: float = 3.0,
        minimum_samples: int = 2,
    ) -> None:
        if type(require_terminal) is not bool:
            raise ValueError("require_terminal must be boolean")
        for name, value in (
            ("state_max_age_sec", state_max_age_sec),
            ("extended_max_age_sec", extended_max_age_sec),
            ("status_max_age_sec", status_max_age_sec),
            ("max_span_sec", max_span_sec),
            ("stable_sec", stable_sec),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                raise ValueError("{} must be positive and finite".format(name))
        if (
            isinstance(minimum_samples, bool)
            or not isinstance(minimum_samples, int)
            or minimum_samples < 1
        ):
            raise ValueError("minimum_samples must be a positive integer")
        self.require_terminal = require_terminal
        self.max_age_sec = {
            "state": float(state_max_age_sec),
            "extended_state": float(extended_max_age_sec),
            "status": float(status_max_age_sec),
        }
        self.max_span_sec = float(max_span_sec)
        self.stable_sec = float(stable_sec)
        self.minimum_samples = minimum_samples
        self._samples: Dict[str, _Sample] = {}
        self._stable_since: Optional[float] = None
        self._lock = threading.RLock()

    @staticmethod
    def _validate_received_at(received_at: float) -> float:
        if (
            isinstance(received_at, bool)
            or not isinstance(received_at, (int, float))
        ):
            raise ValueError("receive time must be a finite non-negative number")
        value = float(received_at)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("receive time must be a finite non-negative number")
        return value

    def observe_state(
        self, *, connected: bool, armed: bool, received_at: float
    ) -> None:
        if type(connected) is not bool or type(armed) is not bool:
            raise ValueError("connected and armed must be boolean")
        self._observe(
            "state",
            {
                "connected": connected,
                "armed": armed,
            },
            received_at,
        )

    def observe_extended_state(
        self, *, landed_state: int, received_at: float
    ) -> None:
        if isinstance(landed_state, bool) or not isinstance(landed_state, int):
            raise ValueError("landed_state must be an integer")
        self._observe(
            "extended_state",
            {"landed_state": landed_state},
            received_at,
        )

    def observe_status(self, *, data: str, received_at: float) -> None:
        parsed: Optional[Dict[str, Any]]
        parse_error: Optional[str]
        try:
            if not isinstance(data, str):
                raise ValueError("status payload is not a string")
            candidate = json.loads(data)
            if not isinstance(candidate, dict):
                raise ValueError("status JSON is not an object")
            parsed = candidate
            parse_error = None
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            parsed = None
            parse_error = str(exc)
        self._observe(
            "status",
            {
                "state": None if parsed is None else parsed.get("state"),
                "arm_transaction_pending": (
                    None
                    if parsed is None
                    else parsed.get("arm_transaction_pending")
                ),
                "valid_json_object": parsed is not None,
                "parse_error": parse_error,
            },
            received_at,
        )

    def _observe(
        self, topic: str, value: Dict[str, Any], received_at: float
    ) -> None:
        received_at = self._validate_received_at(received_at)
        with self._lock:
            prior = self._samples.get(topic)
            sample_value = dict(value)
            sample_value["sample_count"] = (
                1 if prior is None else int(prior.value.get("sample_count", 0)) + 1
            )
            self._samples[topic] = _Sample(received_at, sample_value)
            # Re-evaluate in the callback path.  An unsafe message must break
            # continuity even when a safe replacement arrives before the main
            # polling loop wakes up.
            self._evaluate_locked(received_at)

    def evaluate(self, now: float) -> GroundProofResult:
        now = self._validate_received_at(now)
        with self._lock:
            return self._evaluate_locked(now)

    def _evaluate_locked(self, now: float) -> GroundProofResult:
        # Before a mission start attempt the team adapter may never have come
        # up.  Cleanup can then be proven from MAVROS alone.  Once control may
        # have published ARM, require the status stream as additional evidence
        # that the mission is terminal and its ARM transaction is closed.
        names = (
            ("state", "extended_state", "status")
            if self.require_terminal
            else ("state", "extended_state")
        )
        reasons: List[str] = []
        received_times: List[float] = []
        sample_diagnostics: Dict[str, Dict[str, Any]] = {}

        for name in names:
            sample = self._samples.get(name)
            if sample is None:
                reasons.append("missing_{}".format(name))
                sample_diagnostics[name] = {
                    "received": False,
                    "age_sec": None,
                }
                continue
            age = now - sample.received_at
            received_times.append(sample.received_at)
            details = dict(sample.value)
            details.update(
                {
                    "received": True,
                    "age_sec": round(age, 6),
                }
            )
            sample_diagnostics[name] = details
            if age < 0.0:
                reasons.append("clock_regression_{}".format(name))
            elif age > self.max_age_sec[name]:
                reasons.append("stale_{}".format(name))
            if int(sample.value.get("sample_count", 0)) < self.minimum_samples:
                reasons.append("insufficient_samples_{}".format(name))

        receive_span: Optional[float] = None
        if len(received_times) == len(names):
            receive_span = max(received_times) - min(received_times)
            if receive_span > self.max_span_sec:
                reasons.append("receive_span_exceeded")

        state = self._samples.get("state")
        if state is not None:
            if state.value.get("connected") is not True:
                reasons.append("mavros_disconnected")
            if state.value.get("armed") is not False:
                reasons.append("vehicle_armed")

        extended = self._samples.get("extended_state")
        if (
            extended is not None
            and extended.value.get("landed_state")
            != self.LANDED_STATE_ON_GROUND
        ):
            reasons.append("vehicle_not_on_ground")

        status = self._samples.get("status")
        if self.require_terminal and status is not None:
            if not status.value.get("valid_json_object"):
                reasons.append("invalid_team_status")
            if status.value.get("state") not in self.TERMINAL_STATES:
                reasons.append("mission_not_terminal")
            if status.value.get("arm_transaction_pending") is not False:
                reasons.append("arm_transaction_not_closed")

        safe_now = not reasons
        if safe_now:
            if self._stable_since is None:
                self._stable_since = now
            stable_for = max(0.0, now - self._stable_since)
        else:
            self._stable_since = None
            stable_for = 0.0
        passed = safe_now and stable_for >= self.stable_sec

        diagnostics: Dict[str, Any] = {
            "passed": passed,
            "safe_now": safe_now,
            "require_terminal": self.require_terminal,
            "stable_for_sec": round(stable_for, 6),
            "limits": {
                "max_age_sec": dict(self.max_age_sec),
                "max_receive_span_sec": self.max_span_sec,
                "required_stable_sec": self.stable_sec,
                "minimum_samples_per_topic": self.minimum_samples,
            },
            "receive_span_sec": (
                None if receive_span is None else round(receive_span, 6)
            ),
            "reasons": reasons,
            "samples": sample_diagnostics,
            "clock": "monotonic_receive_time",
        }
        return GroundProofResult(passed, safe_now, stable_for, diagnostics)
