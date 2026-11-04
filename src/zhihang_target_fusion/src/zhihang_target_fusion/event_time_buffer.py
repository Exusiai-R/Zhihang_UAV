"""Per-source monotonic validation and bounded event-time reordering."""

import heapq
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class BufferedEvent:
    source_id: str
    stamp_ns: int
    value: Any
    received_monotonic: float
    sequence: int


@dataclass(frozen=True)
class EventBufferStats:
    accepted: int
    emitted: int
    rejected_source_time: int
    dropped_late: int
    pending: int
    last_emitted_stamp_ns: Optional[int]
    last_received_by_source: Tuple[Tuple[str, Optional[int]], ...]


class EventTimeBuffer:
    """Order asynchronous source batches with a watermark and wait bound.

    Each source must be strictly monotonic.  Across sources, an event becomes
    eligible when all sources have advanced to its timestamp, or when the
    oldest event has waited ``max_wait_sec`` wall-clock seconds.  Exact equal
    timestamps are emitted as one group so simultaneous multi-UAV evidence can
    be fused in one association step.
    """

    def __init__(
        self,
        source_ids: Iterable[str],
        *,
        max_wait_sec: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        normalized = tuple(str(value) for value in source_ids)
        if not normalized or len(set(normalized)) != len(normalized):
            raise ValueError("source_ids must contain unique non-empty values")
        if any(not value for value in normalized):
            raise ValueError("source_ids must contain unique non-empty values")
        if not math.isfinite(max_wait_sec) or max_wait_sec <= 0.0:
            raise ValueError("max_wait_sec must be positive and finite")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self.source_ids = normalized
        self.max_wait_sec = float(max_wait_sec)
        self._clock = clock
        self._latest: Dict[str, Optional[int]] = {
            source_id: None for source_id in normalized
        }
        self._heap: List[Tuple[int, int, BufferedEvent]] = []
        self._sequence = 0
        self._accepted = 0
        self._emitted = 0
        self._rejected_source_time = 0
        self._dropped_late = 0
        self._last_emitted_stamp_ns: Optional[int] = None

    def _now(self, value: Optional[float] = None) -> float:
        result = float(self._clock() if value is None else value)
        if not math.isfinite(result):
            raise ValueError("time value must be finite")
        return result

    def push(
        self,
        source_id: str,
        stamp_ns: int,
        value: Any,
        *,
        received_monotonic: Optional[float] = None,
    ) -> BufferedEvent:
        source_id = str(source_id)
        if source_id not in self._latest:
            raise KeyError("unknown source_id {!r}".format(source_id))
        if not isinstance(stamp_ns, int) or isinstance(stamp_ns, bool) or stamp_ns <= 0:
            raise ValueError("stamp_ns must be a positive integer")
        previous = self._latest[source_id]
        if previous is not None and stamp_ns <= previous:
            self._rejected_source_time += 1
            raise ValueError("{} timestamps must be strictly increasing".format(source_id))
        arrival = self._now(received_monotonic)
        self._sequence += 1
        event = BufferedEvent(source_id, stamp_ns, value, arrival, self._sequence)
        self._latest[source_id] = stamp_ns
        heapq.heappush(self._heap, (stamp_ns, self._sequence, event))
        self._accepted += 1
        return event

    def _discard_late_head(self) -> None:
        while (
            self._heap
            and self._last_emitted_stamp_ns is not None
            and self._heap[0][0] <= self._last_emitted_stamp_ns
        ):
            stamp = self._heap[0][0]
            while self._heap and self._heap[0][0] == stamp:
                heapq.heappop(self._heap)
                self._dropped_late += 1

    def _head_ready(self, now: float) -> bool:
        if not self._heap:
            return False
        stamp, _, event = self._heap[0]
        if all(value is not None for value in self._latest.values()):
            watermark = min(value for value in self._latest.values() if value is not None)
            if stamp <= watermark:
                return True
        return now - event.received_monotonic >= self.max_wait_sec

    def pop_ready_group(
        self, *, now: Optional[float] = None
    ) -> Tuple[BufferedEvent, ...]:
        current = self._now(now)
        self._discard_late_head()
        if not self._head_ready(current):
            return ()
        stamp = self._heap[0][0]
        result = []
        while self._heap and self._heap[0][0] == stamp:
            _, _, event = heapq.heappop(self._heap)
            result.append(event)
        self._last_emitted_stamp_ns = stamp
        self._emitted += len(result)
        return tuple(result)

    @property
    def stats(self) -> EventBufferStats:
        return EventBufferStats(
            accepted=self._accepted,
            emitted=self._emitted,
            rejected_source_time=self._rejected_source_time,
            dropped_late=self._dropped_late,
            pending=len(self._heap),
            last_emitted_stamp_ns=self._last_emitted_stamp_ns,
            last_received_by_source=tuple(
                (source_id, self._latest[source_id]) for source_id in self.source_ids
            ),
        )
