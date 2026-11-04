"""A bounded, thread-safe, latest-only handoff for image callbacks."""

import time
from dataclasses import dataclass
from threading import Condition
from typing import Any, Optional


class LatestFrameClosed(RuntimeError):
    """Raised when a consumer waits on a closed and empty buffer."""


@dataclass(frozen=True)
class FrameRecord:
    value: Any
    timestamp_seconds: float
    sequence: int


@dataclass(frozen=True)
class LatestFrameStats:
    received: int
    consumed: int
    overwritten: int
    dropped_stale: int
    queue_depth: int
    closed: bool


class LatestFrameBuffer:
    """Single-slot buffer: a producer never blocks and old pending work is replaced.

    Capture timestamps are supplied explicitly by the caller.  If freshness is
    enforced, ``now_seconds`` must be supplied from the same clock domain; this
    avoids accidentally mixing ROS simulation time with wall time.
    """

    def __init__(self) -> None:
        self._condition = Condition()
        self._pending: Optional[FrameRecord] = None
        self._sequence = 0
        self._received = 0
        self._consumed = 0
        self._overwritten = 0
        self._dropped_stale = 0
        self._closed = False

    def put(self, value: Any, timestamp_seconds: float) -> int:
        timestamp = float(timestamp_seconds)
        if not (-float("inf") < timestamp < float("inf")):
            raise ValueError("timestamp_seconds must be finite")
        with self._condition:
            if self._closed:
                raise LatestFrameClosed("cannot put into a closed latest-frame buffer")
            self._sequence += 1
            self._received += 1
            if self._pending is not None:
                self._overwritten += 1
            self._pending = FrameRecord(value, timestamp, self._sequence)
            self._condition.notify()
            return self._sequence

    def take(self, timeout: Optional[float] = None, *,
             max_age_seconds: Optional[float] = None,
             now_seconds: Optional[float] = None) -> Optional[FrameRecord]:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must be non-negative")
        if max_age_seconds is not None:
            if max_age_seconds < 0:
                raise ValueError("max_age_seconds must be non-negative")
            if now_seconds is None:
                raise ValueError("now_seconds is required when enforcing freshness")

        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._pending is None and not self._closed:
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._condition.wait(remaining)
            if self._pending is None:
                raise LatestFrameClosed("latest-frame buffer is closed and empty")
            record = self._pending
            self._pending = None
            if max_age_seconds is not None:
                age = float(now_seconds) - record.timestamp_seconds
                if age > max_age_seconds:
                    self._dropped_stale += 1
                    return None
            self._consumed += 1
            return record

    def close(self, drop_pending: bool = False) -> None:
        with self._condition:
            self._closed = True
            if drop_pending:
                self._pending = None
            self._condition.notify_all()

    @property
    def stats(self) -> LatestFrameStats:
        with self._condition:
            return LatestFrameStats(
                received=self._received,
                consumed=self._consumed,
                overwritten=self._overwritten,
                dropped_stale=self._dropped_stale,
                queue_depth=int(self._pending is not None),
                closed=self._closed,
            )
