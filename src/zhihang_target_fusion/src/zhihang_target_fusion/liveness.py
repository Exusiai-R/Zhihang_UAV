"""ROS-independent liveness decisions for target fusion inputs."""

import math
from typing import Optional


def successful_batch_is_live(
    *,
    processed_batches: int,
    last_processed_wall: Optional[float],
    now: float,
    timeout_sec: float,
) -> bool:
    """Return whether a source produced a successful batch recently.

    Rejected batches are intentionally absent from this contract.  They remain
    visible through counters and ``last_error`` in the ROS status payload, while
    a source becomes unavailable only if it stops producing valid batches for
    the bounded liveness interval.
    """

    if isinstance(processed_batches, bool) or not isinstance(processed_batches, int):
        return False
    if processed_batches <= 0 or last_processed_wall is None:
        return False
    values = (last_processed_wall, now, timeout_sec)
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values
    ):
        return False
    last = float(last_processed_wall)
    current = float(now)
    timeout = float(timeout_sec)
    if last < 0.0 or current < last or timeout <= 0.0:
        return False
    return current - last <= timeout
