"""ROS-independent health gate for optional mission dependencies.

The flight adapter receives dependency readiness asynchronously, so a single
``False`` sample must not have the same meaning before and after takeoff:

* preflight requires every dependency to be fresh and continuously ready for a
  configured stability interval;
* in flight, a previously healthy dependency may be unavailable for a short
  grace interval before the aggregate becomes unhealthy;
* malformed input and wall-clock rollback are contract faults.  They latch for
  the lifetime of the gate and never receive an in-flight grace period.

Callers provide monotonic wall-clock seconds.  This module deliberately has no
ROS imports, sleeping, background threads, or recovery/reset API.
"""

from dataclasses import dataclass
import math
import threading
from typing import Dict, Iterable, Optional, Tuple


@dataclass(frozen=True)
class DependencyHealthSnapshot:
    """Last known state of one dependency at snapshot time."""

    name: str
    ready: bool
    fresh: bool
    received_at: Optional[float]
    age_sec: Optional[float]


@dataclass(frozen=True)
class HealthGateSnapshot:
    """Immutable aggregate returned by :meth:`DependencyHealthGate.snapshot`."""

    healthy: bool
    raw_ready: bool
    preflight_ready: bool
    in_flight: bool
    in_grace: bool
    stable_for_sec: float
    unhealthy_for_sec: Optional[float]
    faulted: bool
    reason: str
    dependencies: Tuple[DependencyHealthSnapshot, ...]


@dataclass
class _DependencyRecord:
    ready: bool = False
    received_at: Optional[float] = None
    continuous_ready_since: Optional[float] = None


class DependencyHealthGate:
    """Combine asynchronous readiness heartbeats into a fail-closed decision.

    ``observe`` and ``snapshot`` are thread-safe.  Neither method raises for a
    bad runtime sample: an unknown dependency, non-boolean readiness, invalid
    timestamp, invalid flight flag, or backwards time permanently faults the
    gate.  Constructor errors still raise ``ValueError`` because no safe gate
    can be built from an invalid contract.
    """

    def __init__(
        self,
        dependencies: Iterable[str],
        freshness_timeout_sec: float,
        preflight_stable_sec: float,
        flight_grace_sec: float,
    ) -> None:
        if isinstance(dependencies, (str, bytes)):
            raise ValueError("dependencies must be an iterable of names, not a string")
        try:
            names = tuple(dependencies)
        except TypeError as exc:
            raise ValueError("dependencies must be iterable") from exc
        if not names:
            raise ValueError("at least one dependency is required")
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("dependency names must be non-empty strings")
        if len(set(names)) != len(names):
            raise ValueError("dependency names must be unique")

        timing = {
            "freshness_timeout_sec": freshness_timeout_sec,
            "preflight_stable_sec": preflight_stable_sec,
            "flight_grace_sec": flight_grace_sec,
        }
        invalid = []
        for label, value in timing.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0.0
            ):
                invalid.append(label)
        if invalid:
            raise ValueError(
                "health-gate timing parameters must be positive and finite: "
                + ", ".join(invalid)
            )

        self.dependencies = names
        self.freshness_timeout_sec = float(freshness_timeout_sec)
        self.preflight_stable_sec = float(preflight_stable_sec)
        self.flight_grace_sec = float(flight_grace_sec)
        self._records: Dict[str, _DependencyRecord] = {
            name: _DependencyRecord() for name in names
        }
        self._lock = threading.RLock()
        self._last_wall_time: Optional[float] = None
        self._stable_since: Optional[float] = None
        self._unhealthy_since: Optional[float] = None
        self._fault_reason = ""
        self._fault_at: Optional[float] = None

    @property
    def faulted(self) -> bool:
        with self._lock:
            return bool(self._fault_reason)

    def _latch_fault(self, reason: str, at: Optional[float] = None) -> None:
        if self._fault_reason:
            return
        self._fault_reason = str(reason)
        if at is not None and math.isfinite(at) and at >= 0.0:
            self._fault_at = float(at)
        elif self._last_wall_time is not None:
            self._fault_at = self._last_wall_time
        self._stable_since = None

    def _accept_wall_time(self, value, context: str) -> Optional[float]:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            self._latch_fault("{} wall time is invalid".format(context))
            return None
        normalized = float(value)
        if self._last_wall_time is not None and normalized < self._last_wall_time:
            self._latch_fault(
                "wall time moved backwards during {}".format(context),
                at=self._last_wall_time,
            )
            return None
        self._last_wall_time = normalized
        return normalized

    def observe(self, name: str, ready: bool, received_at: float) -> None:
        """Record one dependency heartbeat using monotonic wall-clock seconds."""

        with self._lock:
            wall_time = self._accept_wall_time(received_at, "dependency observation")
            if wall_time is None or self._fault_reason:
                return
            if not isinstance(name, str) or name not in self._records:
                self._latch_fault("unknown dependency {!r}".format(name), at=wall_time)
                return
            if type(ready) is not bool:
                self._latch_fault(
                    "dependency {!r} readiness must be boolean".format(name),
                    at=wall_time,
                )
                return

            record = self._records[name]
            prior_was_continuous = (
                ready
                and record.ready
                and record.received_at is not None
                and record.continuous_ready_since is not None
                and wall_time - record.received_at <= self.freshness_timeout_sec
            )
            record.ready = ready
            record.received_at = wall_time
            if ready:
                if not prior_was_continuous:
                    record.continuous_ready_since = wall_time
            else:
                record.continuous_ready_since = None
            self._refresh_aggregate(wall_time)

    def _refresh_aggregate(self, now: float) -> bool:
        bad_onsets = []
        continuous_starts = []
        raw_ready = True
        for record in self._records.values():
            if record.received_at is None:
                raw_ready = False
                bad_onsets.append(now)
                record.continuous_ready_since = None
                continue
            if not record.ready:
                raw_ready = False
                bad_onsets.append(record.received_at)
                record.continuous_ready_since = None
                continue
            age = now - record.received_at
            if age > self.freshness_timeout_sec:
                raw_ready = False
                bad_onsets.append(record.received_at + self.freshness_timeout_sec)
                record.continuous_ready_since = None
                continue
            if record.continuous_ready_since is None:
                # This occurs after a previously observed freshness gap.
                record.continuous_ready_since = record.received_at
            continuous_starts.append(record.continuous_ready_since)

        if raw_ready:
            self._stable_since = max(continuous_starts)
            self._unhealthy_since = None
        else:
            self._stable_since = None
            onset = min(bad_onsets) if bad_onsets else now
            if self._unhealthy_since is None:
                self._unhealthy_since = onset
            else:
                self._unhealthy_since = min(self._unhealthy_since, onset)
        return raw_ready

    def snapshot(self, now: float, in_flight: bool = False) -> HealthGateSnapshot:
        """Evaluate aggregate health at ``now``.

        Preflight health becomes true only after a continuous all-ready window.
        In-flight health becomes false only when an ordinary dependency failure
        outlives ``flight_grace_sec``.  A latched contract/clock fault is always
        unhealthy immediately.
        """

        with self._lock:
            wall_time = self._accept_wall_time(now, "health snapshot")
            if wall_time is None:
                wall_time = 0.0 if self._last_wall_time is None else self._last_wall_time
            if type(in_flight) is not bool:
                self._latch_fault("in_flight must be boolean", at=wall_time)
                in_flight = False

            dependency_snapshots = []
            for name in self.dependencies:
                record = self._records[name]
                age = (
                    None
                    if record.received_at is None
                    else max(0.0, wall_time - record.received_at)
                )
                fresh = (
                    age is not None
                    and age <= self.freshness_timeout_sec
                )
                dependency_snapshots.append(
                    DependencyHealthSnapshot(
                        name=name,
                        ready=record.ready,
                        fresh=fresh,
                        received_at=record.received_at,
                        age_sec=age,
                    )
                )

            raw_ready = self._refresh_aggregate(wall_time)
            if self._fault_reason:
                raw_ready = False
                self._stable_since = None
                if self._unhealthy_since is None:
                    self._unhealthy_since = (
                        wall_time if self._fault_at is None else self._fault_at
                    )

            stable_for = (
                0.0
                if self._stable_since is None
                else max(0.0, wall_time - self._stable_since)
            )
            unhealthy_for = (
                None
                if self._unhealthy_since is None
                else max(0.0, wall_time - self._unhealthy_since)
            )
            preflight_ready = (
                not self._fault_reason
                and raw_ready
                and stable_for >= self.preflight_stable_sec
            )
            in_grace = (
                in_flight
                and not self._fault_reason
                and not raw_ready
                and unhealthy_for is not None
                and unhealthy_for < self.flight_grace_sec
            )
            healthy = (
                (raw_ready or in_grace) if in_flight else preflight_ready
            ) and not bool(self._fault_reason)

            if self._fault_reason:
                reason = self._fault_reason
            elif raw_ready and not preflight_ready and not in_flight:
                reason = "dependencies have not remained stable long enough"
            elif raw_ready:
                reason = "ready"
            else:
                bad = []
                for item in dependency_snapshots:
                    if item.received_at is None:
                        bad.append(item.name + ":missing")
                    elif not item.ready:
                        bad.append(item.name + ":not_ready")
                    elif not item.fresh:
                        bad.append(item.name + ":stale")
                reason = "dependency unavailable: " + ", ".join(bad)

            return HealthGateSnapshot(
                healthy=bool(healthy),
                raw_ready=bool(raw_ready),
                preflight_ready=bool(preflight_ready),
                in_flight=in_flight,
                in_grace=bool(in_grace),
                stable_for_sec=stable_for,
                unhealthy_for_sec=unhealthy_for,
                faulted=bool(self._fault_reason),
                reason=reason,
                dependencies=tuple(dependency_snapshots),
            )
