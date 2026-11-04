"""Truth-free geometric and temporal admission checks for world observations."""

from dataclasses import dataclass
import math
from typing import Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ObservationGateDecision:
    accepted: bool
    reason: str = ""


class ObservationGate:
    """Reject impossible map locations and jumps before they enter fusion.

    Dynamic continuity is deliberately source-local.  A bad first hypothesis
    can therefore remain tentative, while it cannot drag a previously accepted
    camera stream hundreds of metres across the map.
    """

    def __init__(
        self,
        *,
        world_bounds_xy: Sequence[float],
        dynamic_class_ids=(6, 7),
        maximum_speed_by_class_mps: Optional[Mapping[str, float]] = None,
        jump_slack_m: float = 12.0,
        reset_after_sec: float = 30.0,
    ):
        if len(world_bounds_xy) != 4:
            raise ValueError("world_bounds_xy must contain xmin, xmax, ymin, ymax")
        self.bounds = tuple(float(value) for value in world_bounds_xy)
        xmin, xmax, ymin, ymax = self.bounds
        if not all(math.isfinite(value) for value in self.bounds) or xmax <= xmin or ymax <= ymin:
            raise ValueError("world bounds are invalid")
        self.dynamic_class_ids = frozenset(int(value) for value in dynamic_class_ids)
        self.maximum_speed_by_class_mps = {
            str(key): float(value)
            for key, value in (maximum_speed_by_class_mps or {}).items()
        }
        if any(not math.isfinite(value) or value <= 0.0
               for value in self.maximum_speed_by_class_mps.values()):
            raise ValueError("dynamic speed limits must be positive and finite")
        self.jump_slack_m = float(jump_slack_m)
        self.reset_after_sec = float(reset_after_sec)
        if (not math.isfinite(self.jump_slack_m) or self.jump_slack_m < 0.0
                or not math.isfinite(self.reset_after_sec) or self.reset_after_sec <= 0.0):
            raise ValueError("observation jump parameters are invalid")
        self._last = {}

    def evaluate(self, stamp_ns, class_id, class_name, position_xy):
        stamp_ns = int(stamp_ns)
        x, y = (float(position_xy[0]), float(position_xy[1]))
        if stamp_ns <= 0 or not math.isfinite(x) or not math.isfinite(y):
            return ObservationGateDecision(False, "observation is not finite")
        xmin, xmax, ymin, ymax = self.bounds
        if not (xmin <= x <= xmax and ymin <= y <= ymax):
            return ObservationGateDecision(False, "observation lies outside search bounds")
        key = (int(class_id), str(class_name))
        previous = self._last.get(key)
        speed_limit = self.maximum_speed_by_class_mps.get(str(class_name))
        if int(class_id) in self.dynamic_class_ids and speed_limit is not None and previous:
            previous_stamp, previous_xy = previous
            dt = float(stamp_ns - previous_stamp) * 1e-9
            if dt <= 0.0:
                return ObservationGateDecision(False, "observation timestamp did not advance")
            if dt <= self.reset_after_sec:
                distance = math.hypot(x - previous_xy[0], y - previous_xy[1])
                if distance > self.jump_slack_m + speed_limit * dt:
                    return ObservationGateDecision(False, "observation implies impossible target speed")
        self._last[key] = (stamp_ns, (x, y))
        return ObservationGateDecision(True)

