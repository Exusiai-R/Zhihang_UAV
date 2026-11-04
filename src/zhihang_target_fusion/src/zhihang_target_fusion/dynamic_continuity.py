"""Stable truth-free admission policy for public dynamic tracks."""

from dataclasses import replace
import math


class DynamicOutputContinuity:
    """Prevent a late false hypothesis from replacing a valid public track.

    The official movers travel at 1 m/s.  A newly created internal track may
    replace the previous one only if its observed position is reachable within
    a configurable speed and localization allowance.  Rejected hypotheses are
    not published, so two or more consecutive outliers cannot move the public
    trajectory endpoint.
    """

    def __init__(self, maximum_reentry_speed_mps=1.5, reentry_slack_m=12.0):
        self.maximum_reentry_speed_mps = float(maximum_reentry_speed_mps)
        self.reentry_slack_m = float(reentry_slack_m)
        if (not math.isfinite(self.maximum_reentry_speed_mps)
                or self.maximum_reentry_speed_mps <= 0.0
                or not math.isfinite(self.reentry_slack_m)
                or self.reentry_slack_m < 0.0):
            raise ValueError("dynamic continuity parameters are invalid")
        self._accepted = {}
        self.rejected = 0

    def filter(self, snapshots):
        accepted = []
        for snapshot in snapshots:
            previous = self._accepted.get(snapshot.class_id)
            if previous is not None:
                dt = float(
                    snapshot.last_observation_stamp_ns
                    - previous.last_observation_stamp_ns) * 1e-9
                distance = math.hypot(
                    snapshot.last_observed_position_xy[0]
                    - previous.last_observed_position_xy[0],
                    snapshot.last_observed_position_xy[1]
                    - previous.last_observed_position_xy[1],
                )
                reachable = self.reentry_slack_m + self.maximum_reentry_speed_mps * max(0.0, dt)
                if dt <= 0.0 or distance > reachable:
                    self.rejected += 1
                    continue
            self._accepted[snapshot.class_id] = snapshot
            accepted.append(snapshot)
        return tuple(accepted)

