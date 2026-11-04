"""Thread-safe fair scheduling for three latest-only image sources.

The scheduler deliberately contains no ROS or ONNX Runtime dependencies.  It
owns one pending slot per UAV and returns records to a single inference worker.
Equal weights produce round-robin service, bounded temporary weights provide a
short-lived priority hint, and the starvation deadline always overrides those
weights.
"""

import math
import time
from dataclasses import dataclass
from threading import Condition
from typing import Any, Callable, Dict, Iterable, Optional, Tuple


class FairSchedulerClosed(RuntimeError):
    """Raised when work is submitted to, or awaited from, a closed scheduler."""


@dataclass(frozen=True)
class ScheduledFrame:
    """One frame removed from a source's latest-only slot."""

    source_id: str
    value: Any
    timestamp_seconds: float
    sequence: int
    source_sequence: int
    queued_monotonic: float


@dataclass(frozen=True)
class SourceStats:
    source_id: str
    received: int
    consumed: int
    overwritten: int
    queue_depth: int
    effective_weight: float
    waiting_seconds: float


@dataclass(frozen=True)
class FairSchedulerStats:
    received: int
    consumed: int
    overwritten: int
    dropped_on_close: int
    queue_depth: int
    closed: bool
    sources: Tuple[SourceStats, ...]


@dataclass
class _SourceState:
    source_id: str
    base_weight: float
    pending: Optional[ScheduledFrame] = None
    source_sequence: int = 0
    received: int = 0
    consumed: int = 0
    overwritten: int = 0
    pending_since: Optional[float] = None
    current_credit: float = 0.0
    temporary_weight: Optional[float] = None
    temporary_weight_until: Optional[float] = None


class FairLatestFrameScheduler:
    """Schedule exactly three latest-frame slots onto one consumer.

    A producer never blocks: putting into an occupied slot replaces its pending
    value and increments that source's overwrite counter.  The original
    ``pending_since`` time is retained across replacements so a high-rate source
    cannot reset its own starvation age.

    Among non-starved sources, smooth weighted round robin is used.  With the
    default equal weights this is strict round robin.  Once a pending source has
    waited ``max_starvation_seconds``, the longest-waiting source is selected
    before all weighted candidates.  Temporary weights are bounded and expire
    automatically, so they cannot disable the starvation guarantee.
    """

    DEFAULT_SOURCE_IDS = ("uav0", "uav1", "uav2")

    def __init__(
        self,
        source_ids: Iterable[str] = DEFAULT_SOURCE_IDS,
        *,
        max_starvation_seconds: float = 1.0,
        max_weight: float = 4.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        normalized = tuple(str(value) for value in source_ids)
        if len(normalized) != 3 or len(set(normalized)) != 3:
            raise ValueError("source_ids must contain exactly three unique values")
        if any(not value for value in normalized):
            raise ValueError("source IDs must be non-empty")
        if not math.isfinite(max_starvation_seconds) or max_starvation_seconds <= 0.0:
            raise ValueError("max_starvation_seconds must be positive and finite")
        if not math.isfinite(max_weight) or max_weight < 1.0:
            raise ValueError("max_weight must be finite and at least 1")
        if not callable(clock):
            raise TypeError("clock must be callable")

        self._condition = Condition()
        self._source_ids = normalized
        self._states: Dict[str, _SourceState] = {
            source_id: _SourceState(source_id, 1.0) for source_id in normalized
        }
        self._max_starvation_seconds = float(max_starvation_seconds)
        self._max_weight = float(max_weight)
        self._clock = clock
        self._cursor = 0
        self._sequence = 0
        self._dropped_on_close = 0
        self._closed = False

    @property
    def source_ids(self) -> Tuple[str, str, str]:
        return self._source_ids  # type: ignore[return-value]

    def _now(self) -> float:
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("scheduler clock returned a non-finite value")
        return now

    def _state(self, source_id: str) -> _SourceState:
        try:
            return self._states[str(source_id)]
        except KeyError as exc:
            raise KeyError("unknown source_id {!r}".format(source_id)) from exc

    def put(self, source_id: str, value: Any, timestamp_seconds: float) -> int:
        """Replace a source's pending frame and return its global sequence."""

        timestamp = float(timestamp_seconds)
        if not math.isfinite(timestamp):
            raise ValueError("timestamp_seconds must be finite")
        now = self._now()
        with self._condition:
            if self._closed:
                raise FairSchedulerClosed("cannot put into a closed scheduler")
            state = self._state(source_id)
            self._sequence += 1
            state.source_sequence += 1
            state.received += 1
            if state.pending is None:
                state.pending_since = now
            else:
                state.overwritten += 1
            state.pending = ScheduledFrame(
                state.source_id,
                value,
                timestamp,
                self._sequence,
                state.source_sequence,
                now,
            )
            self._condition.notify()
            return self._sequence

    def set_temporary_weight(
        self,
        source_id: str,
        weight: float,
        duration_seconds: float,
    ) -> None:
        """Temporarily prioritize a source without bypassing starvation limits."""

        normalized_weight = float(weight)
        duration = float(duration_seconds)
        if (
            not math.isfinite(normalized_weight)
            or normalized_weight < 1.0
            or normalized_weight > self._max_weight
        ):
            raise ValueError("weight must be finite and in [1, max_weight]")
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError("duration_seconds must be positive and finite")
        now = self._now()
        with self._condition:
            if self._closed:
                raise FairSchedulerClosed("cannot change a closed scheduler")
            state = self._state(source_id)
            state.temporary_weight = normalized_weight
            state.temporary_weight_until = now + duration
            # Do not carry old smooth-round-robin credit into a new boost epoch.
            state.current_credit = 0.0
            self._condition.notify_all()

    def clear_temporary_weight(self, source_id: str) -> None:
        with self._condition:
            if self._closed:
                raise FairSchedulerClosed("cannot change a closed scheduler")
            state = self._state(source_id)
            state.temporary_weight = None
            state.temporary_weight_until = None
            state.current_credit = 0.0
            self._condition.notify_all()

    def _effective_weight_locked(self, state: _SourceState, now: float) -> float:
        if state.temporary_weight_until is not None:
            if now < state.temporary_weight_until:
                assert state.temporary_weight is not None
                return state.temporary_weight
            state.temporary_weight = None
            state.temporary_weight_until = None
            state.current_credit = 0.0
        return state.base_weight

    def _round_robin_rank(self, source_id: str) -> int:
        index = self._source_ids.index(source_id)
        return (index - self._cursor) % len(self._source_ids)

    def _choose_locked(self, now: float) -> _SourceState:
        candidates = tuple(
            state for state in self._states.values() if state.pending is not None
        )
        if not candidates:
            raise RuntimeError("cannot choose without a pending source")

        starved = tuple(
            state
            for state in candidates
            if state.pending_since is not None
            and now - state.pending_since >= self._max_starvation_seconds
        )
        if starved:
            # Oldest pending source wins; round-robin position resolves exact ties.
            selected = min(
                starved,
                key=lambda state: (
                    state.pending_since,
                    self._round_robin_rank(state.source_id),
                ),
            )
        else:
            total_weight = 0.0
            for state in candidates:
                weight = self._effective_weight_locked(state, now)
                state.current_credit += weight
                total_weight += weight
            selected = min(
                candidates,
                key=lambda state: (
                    -state.current_credit,
                    self._round_robin_rank(state.source_id),
                ),
            )
            selected.current_credit -= total_weight

        selected_index = self._source_ids.index(selected.source_id)
        self._cursor = (selected_index + 1) % len(self._source_ids)
        return selected

    def take(self, timeout: Optional[float] = None) -> Optional[ScheduledFrame]:
        """Return the next fair record, ``None`` on timeout, or raise when closed."""

        if timeout is not None:
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout < 0.0:
                raise ValueError("timeout must be non-negative and finite")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while not any(state.pending is not None for state in self._states.values()):
                if self._closed:
                    raise FairSchedulerClosed("scheduler is closed and empty")
                if deadline is None:
                    self._condition.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return None
                    self._condition.wait(remaining)

            now = self._now()
            selected = self._choose_locked(now)
            record = selected.pending
            assert record is not None
            selected.pending = None
            selected.pending_since = None
            selected.consumed += 1
            return record

    def close(self, drop_pending: bool = False) -> None:
        """Close producers and wake all consumers, optionally discarding work."""

        with self._condition:
            self._closed = True
            if drop_pending:
                for state in self._states.values():
                    if state.pending is not None:
                        self._dropped_on_close += 1
                        state.pending = None
                        state.pending_since = None
            self._condition.notify_all()

    @property
    def stats(self) -> FairSchedulerStats:
        now = self._now()
        with self._condition:
            source_stats = []
            for source_id in self._source_ids:
                state = self._states[source_id]
                waiting = (
                    0.0
                    if state.pending_since is None
                    else max(0.0, now - state.pending_since)
                )
                source_stats.append(
                    SourceStats(
                        source_id=source_id,
                        received=state.received,
                        consumed=state.consumed,
                        overwritten=state.overwritten,
                        queue_depth=int(state.pending is not None),
                        effective_weight=self._effective_weight_locked(state, now),
                        waiting_seconds=waiting,
                    )
                )
            return FairSchedulerStats(
                received=sum(item.received for item in source_stats),
                consumed=sum(item.consumed for item in source_stats),
                overwritten=sum(item.overwritten for item in source_stats),
                dropped_on_close=self._dropped_on_close,
                queue_depth=sum(item.queue_depth for item in source_stats),
                closed=self._closed,
                sources=tuple(source_stats),
            )
