"""Deterministic, ROS-independent planner for bounded active revisits.

The normal coverage route remains the safety baseline.  This module only uses
the time left after that route and the audited landing reserve.  It ranks weak
coverage cells, assigns them to healthy aircraft by predicted finish time, and
refuses any detour that cannot finish before the deadline.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Iterable, Optional, Sequence, Tuple


UAV_COUNT = 3


def _finite(value, label, *, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("{} must be numeric".format(label))
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("{} must be finite".format(label))
    if minimum is not None and result < minimum:
        raise ValueError("{} must be at least {}".format(label, minimum))
    return result


def _unit_interval(value, label):
    result = _finite(value, label, minimum=0.0)
    if result > 1.0:
        raise ValueError("{} must not exceed 1".format(label))
    return result


@dataclass(frozen=True)
class SurveyCell:
    cell_id: str
    x: float
    y: float
    pass_count: int
    last_observed_sec: Optional[float]
    best_detection_confidence: float = 0.0
    occlusion_ratio: float = 0.0
    localization_std_m: float = 0.0
    unresolved_target: bool = False

    def __post_init__(self):
        if not isinstance(self.cell_id, str) or not self.cell_id.strip():
            raise ValueError("cell_id must be non-empty")
        object.__setattr__(self, "cell_id", self.cell_id.strip())
        object.__setattr__(self, "x", _finite(self.x, "x"))
        object.__setattr__(self, "y", _finite(self.y, "y"))
        if isinstance(self.pass_count, bool) or not isinstance(self.pass_count, int):
            raise ValueError("pass_count must be an integer")
        if self.pass_count < 0:
            raise ValueError("pass_count cannot be negative")
        if self.last_observed_sec is not None:
            object.__setattr__(
                self,
                "last_observed_sec",
                _finite(self.last_observed_sec, "last_observed_sec", minimum=0.0),
            )
        object.__setattr__(
            self,
            "best_detection_confidence",
            _unit_interval(self.best_detection_confidence, "best_detection_confidence"),
        )
        object.__setattr__(
            self, "occlusion_ratio", _unit_interval(self.occlusion_ratio, "occlusion_ratio")
        )
        object.__setattr__(
            self,
            "localization_std_m",
            _finite(self.localization_std_m, "localization_std_m", minimum=0.0),
        )
        if type(self.unresolved_target) is not bool:
            raise ValueError("unresolved_target must be boolean")


@dataclass(frozen=True)
class RevisitVehicle:
    uav_index: int
    x: float
    y: float
    cruise_speed_mps: float
    committed_remaining_m: float
    healthy: bool = True

    def __post_init__(self):
        if (
            isinstance(self.uav_index, bool)
            or not isinstance(self.uav_index, int)
            or self.uav_index not in range(UAV_COUNT)
        ):
            raise ValueError("uav_index must be 0, 1, or 2")
        for name in ("x", "y"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        object.__setattr__(
            self,
            "cruise_speed_mps",
            _finite(self.cruise_speed_mps, "cruise_speed_mps", minimum=0.01),
        )
        object.__setattr__(
            self,
            "committed_remaining_m",
            _finite(self.committed_remaining_m, "committed_remaining_m", minimum=0.0),
        )
        if type(self.healthy) is not bool:
            raise ValueError("healthy must be boolean")


@dataclass(frozen=True)
class RevisitConfig:
    mission_deadline_sec: float
    landing_reserve_sec: float
    required_passes: int = 1
    stale_after_sec: float = 90.0
    localization_scale_m: float = 15.0
    minimum_priority: float = 0.35
    dwell_sec: float = 2.0
    maximum_tasks_per_uav: int = 4

    def __post_init__(self):
        for name in (
            "mission_deadline_sec",
            "landing_reserve_sec",
            "stale_after_sec",
            "localization_scale_m",
            "dwell_sec",
        ):
            object.__setattr__(
                self, name, _finite(getattr(self, name), name, minimum=0.0)
            )
        if self.mission_deadline_sec <= self.landing_reserve_sec:
            raise ValueError("mission deadline must exceed the landing reserve")
        if self.stale_after_sec <= 0.0 or self.localization_scale_m <= 0.0:
            raise ValueError("stale and localization scales must be positive")
        object.__setattr__(
            self, "minimum_priority", _unit_interval(self.minimum_priority, "minimum_priority")
        )
        for name in ("required_passes", "maximum_tasks_per_uav"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("{} must be a positive integer".format(name))


@dataclass(frozen=True)
class RevisitTask:
    cell_id: str
    uav_index: int
    sequence: int
    x: float
    y: float
    priority: float
    predicted_finish_sec: float
    reason: str


@dataclass(frozen=True)
class RevisitPlan:
    generated_at_sec: float
    tasks: Tuple[RevisitTask, ...]
    rejected_cell_ids: Tuple[str, ...]
    predicted_finish_by_uav_sec: Tuple[float, float, float]


def revisit_priority(cell: SurveyCell, now_sec: float, config: RevisitConfig):
    """Return a bounded score and an auditable plain-language reason."""

    now = _finite(now_sec, "now_sec", minimum=0.0)
    if cell.last_observed_sec is not None and cell.last_observed_sec > now:
        raise ValueError("cell observation time is in the future")
    pass_need = max(0.0, 1.0 - cell.pass_count / float(config.required_passes))
    if cell.last_observed_sec is None:
        staleness = 1.0
    else:
        staleness = min(1.0, (now - cell.last_observed_sec) / config.stale_after_sec)
    uncertainty = min(1.0, cell.localization_std_m / config.localization_scale_m)
    # Medium-confidence candidates benefit most from a second look.  A very
    # low confidence is normally background; a high confidence is already
    # settled unless its location or visibility is poor.
    suspicion = 1.0 - min(1.0, abs(cell.best_detection_confidence - 0.55) / 0.55)
    if cell.unresolved_target:
        suspicion = 1.0
    priority = min(
        1.0,
        0.38 * pass_need
        + 0.16 * staleness
        + 0.20 * uncertainty
        + 0.16 * cell.occlusion_ratio
        + 0.10 * suspicion,
    )
    reasons = []
    if pass_need > 0.0:
        reasons.append("coverage incomplete")
    if cell.occlusion_ratio >= 0.35:
        reasons.append("target partly hidden")
    if uncertainty >= 0.5:
        reasons.append("position uncertain")
    if cell.unresolved_target:
        reasons.append("target needs confirmation")
    if not reasons:
        reasons.append("older weak observation")
    return priority, ", ".join(reasons)


def plan_active_revisits(
    cells: Sequence[SurveyCell],
    vehicles: Sequence[RevisitVehicle],
    now_sec: float,
    config: RevisitConfig,
) -> RevisitPlan:
    """Assign useful revisits without consuming the landing reserve.

    Candidate ordering is priority-first.  Each candidate goes to the healthy
    aircraft with the earliest predicted finish after its already committed
    route and previously assigned revisits.  Ties use the UAV index, keeping
    replay and test results byte-for-byte deterministic.
    """

    now = _finite(now_sec, "now_sec", minimum=0.0)
    if not isinstance(config, RevisitConfig):
        raise ValueError("config must be RevisitConfig")
    if len({cell.cell_id for cell in cells}) != len(cells):
        raise ValueError("cell IDs must be unique")
    if len({vehicle.uav_index for vehicle in vehicles}) != len(vehicles):
        raise ValueError("vehicle IDs must be unique")
    if any(not isinstance(item, SurveyCell) for item in cells):
        raise ValueError("cells must contain SurveyCell values")
    if any(not isinstance(item, RevisitVehicle) for item in vehicles):
        raise ValueError("vehicles must contain RevisitVehicle values")

    cutoff = config.mission_deadline_sec - config.landing_reserve_sec
    state: Dict[int, Dict[str, float]] = {}
    for vehicle in vehicles:
        if not vehicle.healthy:
            continue
        initial_finish = now + vehicle.committed_remaining_m / vehicle.cruise_speed_mps
        if initial_finish <= cutoff:
            state[vehicle.uav_index] = {
                "x": vehicle.x,
                "y": vehicle.y,
                "finish": initial_finish,
                "speed": vehicle.cruise_speed_mps,
                "count": 0,
            }

    ranked = []
    for cell in cells:
        priority, reason = revisit_priority(cell, now, config)
        if priority >= config.minimum_priority:
            ranked.append((priority, cell.cell_id, cell, reason))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    tasks = []
    rejected = []
    for priority, _cell_id, cell, reason in ranked:
        choices = []
        for index, row in state.items():
            if int(row["count"]) >= config.maximum_tasks_per_uav:
                continue
            distance = math.hypot(cell.x - row["x"], cell.y - row["y"])
            finish = row["finish"] + distance / row["speed"] + config.dwell_sec
            if finish <= cutoff:
                choices.append((finish, index, distance))
        if not choices:
            rejected.append(cell.cell_id)
            continue
        finish, index, _distance = min(choices)
        row = state[index]
        sequence = int(row["count"])
        tasks.append(
            RevisitTask(
                cell.cell_id,
                index,
                sequence,
                cell.x,
                cell.y,
                priority,
                finish,
                reason,
            )
        )
        row.update(x=cell.x, y=cell.y, finish=finish, count=sequence + 1)

    finish_by_uav = [now, now, now]
    for index, row in state.items():
        finish_by_uav[index] = row["finish"]
    return RevisitPlan(
        now,
        tuple(sorted(tasks, key=lambda item: (item.uav_index, item.sequence))),
        tuple(rejected),
        tuple(finish_by_uav),
    )
