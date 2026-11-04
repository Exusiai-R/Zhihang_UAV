"""Fail-closed, ROS-independent three-UAV task supervision.

The coordinator owns task *assignments*, never vehicle control.  Each task has
one owner, an unavailable owner keeps its task during a bounded grace period,
and only then may the task move to the least-loaded healthy vehicle.  Recovery
does not pre-empt an already reassigned task, preventing assignment flapping.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Dict, FrozenSet, Iterable, Optional, Sequence, Tuple


UAV_COUNT = 3
FAULT_STATES: FrozenSet[str] = frozenset(
    ("ABORTED", "FAILSAFE_LATCHED", "EMERGENCY_LAND", "INVALID")
)


def _finite_time(value: float, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("{} must be finite and non-negative".format(label))
    return float(value)


@dataclass(frozen=True)
class UavObservation:
    uav_index: int
    received_at: float
    connected: bool
    healthy: bool
    armed: bool
    mission_state: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.uav_index, bool)
            or not isinstance(self.uav_index, int)
            or not 0 <= self.uav_index < UAV_COUNT
        ):
            raise ValueError("uav_index must be one of 0, 1, 2")
        object.__setattr__(
            self, "received_at", _finite_time(self.received_at, "received_at")
        )
        for name in ("connected", "healthy", "armed"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("{} must be boolean".format(name))
        if not isinstance(self.mission_state, str) or not self.mission_state.strip():
            raise ValueError("mission_state must be a non-empty string")
        object.__setattr__(self, "mission_state", self.mission_state.strip().upper())


@dataclass(frozen=True)
class UavAvailability:
    uav_index: int
    available: bool
    reason: str
    age_sec: Optional[float]
    mission_state: str


@dataclass(frozen=True)
class TaskAssignment:
    task_id: str
    original_uav: int
    assigned_uav: Optional[int]
    generation: int
    reassignment_count: int
    state: str
    reason: str


@dataclass(frozen=True)
class FleetSnapshot:
    generated_at: float
    assignments: Tuple[TaskAssignment, ...]
    vehicles: Tuple[UavAvailability, ...]
    ready_vehicle_count: int
    completed_task_count: int
    all_tasks_complete: bool


@dataclass
class _TaskRecord:
    task_id: str
    original_uav: int
    assigned_uav: Optional[int]
    generation: int = 0
    reassignment_count: int = 0
    completed: bool = False
    state: str = "ASSIGNED"
    reason: str = "initial deterministic assignment"


class FleetCoordinator:
    """Stateful three-task supervisor with bounded deterministic failover."""

    def __init__(
        self,
        task_ids: Sequence[str],
        *,
        status_timeout_sec: float = 2.0,
        failure_grace_sec: float = 3.0,
        max_reassignments_per_task: int = 2,
    ) -> None:
        if isinstance(task_ids, (str, bytes)):
            raise ValueError("task_ids must be a three-item sequence")
        normalized = tuple(task.strip() for task in task_ids if isinstance(task, str))
        if len(normalized) != UAV_COUNT or any(not task for task in normalized):
            raise ValueError("exactly three non-empty task IDs are required")
        if len(set(normalized)) != UAV_COUNT:
            raise ValueError("task IDs must be unique")
        self.status_timeout_sec = self._positive(
            status_timeout_sec, "status_timeout_sec"
        )
        self.failure_grace_sec = self._positive(
            failure_grace_sec, "failure_grace_sec"
        )
        if (
            isinstance(max_reassignments_per_task, bool)
            or not isinstance(max_reassignments_per_task, int)
            or max_reassignments_per_task < 1
        ):
            raise ValueError("max_reassignments_per_task must be a positive integer")
        self.max_reassignments_per_task = max_reassignments_per_task
        self._tasks: Dict[str, _TaskRecord] = {
            task_id: _TaskRecord(task_id, index, index)
            for index, task_id in enumerate(normalized)
        }
        self._observations: Dict[int, UavObservation] = {}
        self._unavailable_since: Dict[int, Optional[float]] = {
            index: None for index in range(UAV_COUNT)
        }
        self._last_now: Optional[float] = None
        self._lock = threading.RLock()

    @staticmethod
    def _positive(value: float, label: str) -> float:
        result = _finite_time(value, label)
        if result <= 0.0:
            raise ValueError("{} must be positive".format(label))
        return result

    @property
    def task_ids(self) -> Tuple[str, ...]:
        return tuple(self._tasks)

    def _accept_now(self, value: float) -> float:
        now = _finite_time(value, "wall time")
        if self._last_now is not None and now < self._last_now:
            raise ValueError("wall time moved backwards")
        self._last_now = now
        return now

    def observe(self, observation: UavObservation) -> None:
        if not isinstance(observation, UavObservation):
            raise ValueError("observation must be UavObservation")
        with self._lock:
            previous = self._observations.get(observation.uav_index)
            if previous is not None and observation.received_at < previous.received_at:
                raise ValueError("UAV observation time moved backwards")
            self._observations[observation.uav_index] = observation

    def complete_task(self, uav_index: int, task_id: str, now: float) -> None:
        with self._lock:
            self._accept_now(now)
            if task_id not in self._tasks:
                raise ValueError("unknown task_id")
            record = self._tasks[task_id]
            if record.completed:
                return
            if record.assigned_uav != uav_index:
                raise ValueError("only the current task owner may complete a task")
            record.completed = True
            record.state = "COMPLETED"
            record.reason = "completion accepted from current owner"

    def _availability(self, uav_index: int, now: float) -> UavAvailability:
        observation = self._observations.get(uav_index)
        if observation is None:
            return UavAvailability(uav_index, False, "missing", None, "UNKNOWN")
        age = max(0.0, now - observation.received_at)
        if age > self.status_timeout_sec:
            return UavAvailability(
                uav_index, False, "stale", age, observation.mission_state
            )
        if not observation.connected:
            return UavAvailability(
                uav_index, False, "disconnected", age, observation.mission_state
            )
        if not observation.healthy:
            return UavAvailability(
                uav_index, False, "unhealthy", age, observation.mission_state
            )
        if observation.mission_state in FAULT_STATES:
            return UavAvailability(
                uav_index,
                False,
                "fault_state:" + observation.mission_state,
                age,
                observation.mission_state,
            )
        return UavAvailability(uav_index, True, "ready", age, observation.mission_state)

    def _select_candidate(
        self, available: Iterable[int], excluded: Optional[int]
    ) -> Optional[int]:
        candidates = [index for index in available if index != excluded]
        if not candidates:
            return None
        load = {index: 0 for index in candidates}
        for record in self._tasks.values():
            if (
                not record.completed
                and record.assigned_uav in load
                and record.state not in ("UNASSIGNED", "EXHAUSTED")
            ):
                load[record.assigned_uav] += 1
        return min(candidates, key=lambda index: (load[index], index))

    def snapshot(self, now: float) -> FleetSnapshot:
        with self._lock:
            wall_time = self._accept_now(now)
            vehicles = tuple(
                self._availability(index, wall_time) for index in range(UAV_COUNT)
            )
            available = {item.uav_index for item in vehicles if item.available}
            reasons = {item.uav_index: item.reason for item in vehicles}
            for index in range(UAV_COUNT):
                if index in available:
                    self._unavailable_since[index] = None
                elif self._unavailable_since[index] is None:
                    observation = self._observations.get(index)
                    reason = reasons[index]
                    if observation is None:
                        onset = wall_time
                    elif reason == "stale":
                        onset = observation.received_at + self.status_timeout_sec
                    else:
                        onset = observation.received_at
                    self._unavailable_since[index] = min(wall_time, onset)

            for record in self._tasks.values():
                if record.completed:
                    continue
                owner = record.assigned_uav
                if owner is not None and owner in available:
                    record.state = "ASSIGNED" if record.generation == 0 else "REASSIGNED"
                    record.reason = "current owner is healthy"
                    continue

                unavailable_since = (
                    wall_time if owner is None else self._unavailable_since[owner]
                )
                grace_elapsed = (
                    owner is None
                    or unavailable_since is not None
                    and wall_time - unavailable_since >= self.failure_grace_sec
                )
                if not grace_elapsed:
                    record.state = "AT_RISK"
                    record.reason = "owner {} within failure grace: {}".format(
                        owner, reasons.get(owner, "unknown")
                    )
                    continue

                if record.reassignment_count >= self.max_reassignments_per_task:
                    record.assigned_uav = None
                    record.state = "EXHAUSTED"
                    record.reason = "task reassignment limit reached"
                    continue

                candidate = self._select_candidate(available, owner)
                if candidate is None:
                    record.assigned_uav = None
                    record.state = "UNASSIGNED"
                    record.reason = "no healthy replacement vehicle"
                    continue

                record.assigned_uav = candidate
                record.generation += 1
                record.reassignment_count += 1
                record.state = "REASSIGNED"
                record.reason = "owner failure exceeded grace; assigned to least-loaded UAV"

            assignments = tuple(
                TaskAssignment(
                    task_id=record.task_id,
                    original_uav=record.original_uav,
                    assigned_uav=record.assigned_uav,
                    generation=record.generation,
                    reassignment_count=record.reassignment_count,
                    state=record.state,
                    reason=record.reason,
                )
                for record in self._tasks.values()
            )
            completed = sum(1 for record in self._tasks.values() if record.completed)
            return FleetSnapshot(
                generated_at=wall_time,
                assignments=assignments,
                vehicles=vehicles,
                ready_vehicle_count=len(available),
                completed_task_count=completed,
                all_tasks_complete=completed == len(self._tasks),
            )
