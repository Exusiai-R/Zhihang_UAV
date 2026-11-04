"""Bounded, asynchronous flight-event recording primitives.

The recorder is deliberately ROS-independent.  Calls from a control loop only
serialize an event and append it to a bounded in-memory queue; all filesystem
I/O happens on one daemon writer thread.  Runtime I/O and serialization errors
are retained as diagnostics and are never raised from :meth:`record_event` or
:meth:`write_terminal_summary`.

JSONL records are appended with ``O_APPEND`` and one ``os.write`` call per
record.  The terminal summary and run manifest use same-directory temporary
files, are fsynced, and are atomically installed with ``os.replace``.
"""

from __future__ import annotations

from array import array
from collections import deque
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, Mapping, Optional, Sequence, Tuple
import uuid


SCHEMA_VERSION = 2
MANIFEST_SCHEMA_VERSION = 1
DEFAULT_INTERVAL_BIN_WIDTH_MS = 0.1
DEFAULT_INTERVAL_MAX_TRACKED_MS = 2000.0
MAX_INTERVAL_HISTOGRAM_BINS = 250000
_INTERVAL_KINDS = ("loop", "setpoint")
_INTERVAL_SCOPES = ("full", "armed")
DEFAULT_FORBIDDEN_ROOTS = (
    Path("/home/exusiai/PX4_Firmware"),
    Path("/home/exusiai/XTDrone"),
    Path("/home/exusiai/zhihang_ws"),
)


@dataclass(frozen=True)
class RecorderStatus:
    """Immutable recorder health snapshot suitable for status publication."""

    enabled: bool
    accepting_events: bool
    queue_depth: int
    capacity: int
    enqueued_events: int
    written_events: int
    dropped_events: int
    rejected_events: int
    write_errors: int
    summary_requested: bool
    summary_written: bool
    writer_alive: bool
    closed: bool
    started: bool
    timing_valid: bool
    interval_samples: int
    interval_rejections: int
    interval_overflowed_series: Tuple[str, ...]
    last_error: str


class StreamingIntervalStatistics:
    """Constant-memory, conservative timing statistics for long missions.

    Four independent series are maintained: full-run and armed-only samples
    for the control loop and the position-setpoint publisher.  Every finite
    sample contributes to an exact count and exact maximum.  P50/P95 use a
    fixed-width histogram and report the upper edge of the selected bin, so
    quantization is conservative and can never turn a threshold failure into
    a pass.  Values above the tracked range have their own bucket and exact
    maximum.  Memory and add-time are independent of mission duration.

    Once invalid input is observed, ``valid`` remains false for the lifetime
    of the object.  There is deliberately no sample-capacity failure mode: a
    legitimate low-RTF P2 flight must not abort because wall time is long.
    """

    def __init__(
        self,
        bin_width_ms: float = DEFAULT_INTERVAL_BIN_WIDTH_MS,
        max_tracked_ms: float = DEFAULT_INTERVAL_MAX_TRACKED_MS,
    ) -> None:
        if (
            isinstance(bin_width_ms, bool)
            or not math.isfinite(float(bin_width_ms))
            or float(bin_width_ms) <= 0.0
            or isinstance(max_tracked_ms, bool)
            or not math.isfinite(float(max_tracked_ms))
            or float(max_tracked_ms) <= 0.0
        ):
            raise ValueError("histogram timing parameters must be positive and finite")
        self._bin_width_ms = float(bin_width_ms)
        self._max_tracked_ms = float(max_tracked_ms)
        self._normal_bin_count = int(
            math.ceil(self._max_tracked_ms / self._bin_width_ms)
        )
        if self._normal_bin_count > MAX_INTERVAL_HISTOGRAM_BINS:
            raise ValueError(
                "interval histogram exceeds the hard {}-bin memory bound".format(
                    MAX_INTERVAL_HISTOGRAM_BINS
                )
            )
        # Index 0 represents exactly zero.  Indices 1..N represent the upper
        # edge of each normal bin; N+1 is the above-range bucket.
        histogram_size = self._normal_bin_count + 2
        self._histograms: Dict[str, Dict[str, array]] = {
            scope: {
                kind: array("Q", [0]) * histogram_size
                for kind in _INTERVAL_KINDS
            }
            for scope in _INTERVAL_SCOPES
        }
        self._counts: Dict[str, Dict[str, int]] = {
            scope: {kind: 0 for kind in _INTERVAL_KINDS}
            for scope in _INTERVAL_SCOPES
        }
        self._maxima_ms: Dict[str, Dict[str, Optional[float]]] = {
            scope: {kind: None for kind in _INTERVAL_KINDS}
            for scope in _INTERVAL_SCOPES
        }
        self._valid = True
        self._rejected_samples = 0
        self._last_error = ""
        self._lock = threading.Lock()

    def add(self, kind: str, interval_sec: float, *, armed: bool) -> bool:
        """Add one interval to the full series and, when armed, armed series."""

        with self._lock:
            try:
                if kind not in _INTERVAL_KINDS:
                    raise ValueError("interval kind must be 'loop' or 'setpoint'")
                if type(armed) is not bool:
                    raise ValueError("armed must be boolean")
                value = float(interval_sec)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("interval_sec must be finite and non-negative")

                destinations = [("full", kind)]
                if armed:
                    destinations.append(("armed", kind))
                for scope, series_kind in destinations:
                    value_ms = value * 1000.0
                    if value_ms > self._max_tracked_ms:
                        bin_index = self._normal_bin_count + 1
                    elif value_ms <= 0.0:
                        bin_index = 0
                    else:
                        bin_index = min(
                            self._normal_bin_count,
                            int(math.ceil(value_ms / self._bin_width_ms)),
                        )
                    self._histograms[scope][series_kind][bin_index] += 1
                    self._counts[scope][series_kind] += 1
                    previous_max = self._maxima_ms[scope][series_kind]
                    if previous_max is None or value_ms > previous_max:
                        self._maxima_ms[scope][series_kind] = value_ms
                return True
            except Exception as exc:
                self._valid = False
                self._rejected_samples += 1
                self._last_error = str(exc)
                return False

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def counters(self) -> Dict[str, Any]:
        """Return an O(1) health/count snapshot for control-path status."""

        with self._lock:
            return {
                "valid": self._valid,
                "rejected_samples": self._rejected_samples,
                "overflowed_series": [],
                "interval_samples": sum(
                    self._counts["full"][kind] for kind in _INTERVAL_KINDS
                ),
                "above_range_samples": sum(
                    int(self._histograms[scope][kind][-1])
                    for scope in _INTERVAL_SCOPES
                    for kind in _INTERVAL_KINDS
                ),
            }

    def _series_summary(
        self,
        histogram: Sequence[int],
        count: int,
        maximum_ms: Optional[float],
    ) -> Dict[str, Any]:
        if count <= 0 or maximum_ms is None:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}

        def percentile(fraction: float) -> float:
            rank = max(1, int(math.ceil(fraction * count)))
            cumulative = 0
            for index, frequency in enumerate(histogram[:-1]):
                cumulative += int(frequency)
                if cumulative >= rank:
                    return min(
                        self._max_tracked_ms,
                        index * self._bin_width_ms,
                    )
            # The desired rank lies in the above-range bucket.  Returning the
            # exact maximum is deliberately conservative.
            return maximum_ms

        return {
            "count": count,
            "p50_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "max_ms": maximum_ms,
        }

    def summary(self) -> Dict[str, Any]:
        """Return a conservative nearest-rank summary for all series."""

        with self._lock:
            histograms = {
                scope: {
                    kind: tuple(self._histograms[scope][kind])
                    for kind in _INTERVAL_KINDS
                }
                for scope in _INTERVAL_SCOPES
            }
            counts = {
                scope: dict(self._counts[scope]) for scope in _INTERVAL_SCOPES
            }
            maxima = {
                scope: dict(self._maxima_ms[scope]) for scope in _INTERVAL_SCOPES
            }
            valid = self._valid
            rejected = self._rejected_samples
        return {
            "valid": valid,
            "method": "streaming_fixed_histogram_upper_bound_v1",
            "bin_width_ms": self._bin_width_ms,
            "max_tracked_ms": self._max_tracked_ms,
            "max_samples_per_series": None,
            "rejected_samples": rejected,
            "overflowed_series": [],
            "full": {
                kind: self._series_summary(
                    histograms["full"][kind],
                    counts["full"][kind],
                    maxima["full"][kind],
                )
                for kind in _INTERVAL_KINDS
            },
            "armed": {
                kind: self._series_summary(
                    histograms["armed"][kind],
                    counts["armed"][kind],
                    maxima["armed"][kind],
                )
                for kind in _INTERVAL_KINDS
            },
            "above_range_samples": {
                scope: {
                    kind: int(histograms[scope][kind][-1])
                    for kind in _INTERVAL_KINDS
                }
                for scope in _INTERVAL_SCOPES
            },
        }


# Compatibility import for older tooling.  The implementation is now
# streaming and conservative; it no longer retains an unbounded Python list.
ExactIntervalStatistics = StreamingIntervalStatistics


class FlightRecorder:
    """Record a bounded stream of flight events without blocking control I/O.

    ``output_dir`` is always supplied by the caller.  A path resolving inside
    an official PX4, XTDrone, or competition workspace is rejected by disabling
    the recorder before any file is created.  Operational failures likewise
    disable or degrade recording rather than propagating into the caller.

    Once a terminal summary is requested, the event stream is latched: further
    events and further summaries are rejected.  This makes the first terminal
    outcome auditable and prevents a restart race from overwriting it.
    """

    EVENTS_FILENAME = "flight_events.jsonl"
    SUMMARY_FILENAME = "mission_summary.json"

    def __init__(
        self,
        output_dir: os.PathLike,
        *,
        run_id: Optional[str] = None,
        capacity: int = 1024,
        max_event_bytes: int = 65536,
        fsync_interval_sec: float = 1.0,
        interval_bin_width_ms: float = DEFAULT_INTERVAL_BIN_WIDTH_MS,
        interval_max_tracked_ms: float = DEFAULT_INTERVAL_MAX_TRACKED_MS,
        armed_warmup_sec: float = 3.0,
        deferred_start: bool = False,
        forbidden_roots: Sequence[os.PathLike] = DEFAULT_FORBIDDEN_ROOTS,
    ) -> None:
        self._condition = threading.Condition(threading.Lock())
        self._queue: Deque[Tuple[Dict[str, Any], bytes]] = deque()
        self._capacity = int(capacity)
        self._max_event_bytes = int(max_event_bytes)
        self._fsync_interval_sec = float(fsync_interval_sec)
        self._run_id = str(run_id or uuid.uuid4().hex)
        self._sequence = 0
        self._enabled = False
        self._accepting_events = False
        self._stop_requested = False
        self._closed = False
        self._started = False
        self._writer_busy = False
        self._summary_requested = False
        self._summary_written = False
        self._summary_pending: Optional[Dict[str, Any]] = None
        self._enqueued_events = 0
        self._written_events = 0
        self._dropped_events = 0
        self._rejected_events = 0
        self._write_errors = 0
        self._last_error = ""
        self._armed_warmup_sec = float(armed_warmup_sec)
        self._armed_since_monotonic: Optional[float] = None
        self._armed_warmup_excluded = 0
        self._thread: Optional[threading.Thread] = None
        self._output_dir: Optional[Path] = None
        self._events_path: Optional[Path] = None
        self._summary_path: Optional[Path] = None
        self._resolved_forbidden_roots: Tuple[Path, ...] = ()
        self._interval_statistics: Optional[StreamingIntervalStatistics] = None

        if self._capacity < 1:
            self._disable("capacity must be at least one")
            return
        if self._max_event_bytes < 256:
            self._disable("max_event_bytes must be at least 256")
            return
        if not math.isfinite(self._fsync_interval_sec) or self._fsync_interval_sec <= 0.0:
            self._disable("fsync_interval_sec must be positive and finite")
            return
        if (
            not math.isfinite(self._armed_warmup_sec)
            or self._armed_warmup_sec < 0.0
        ):
            self._disable("armed_warmup_sec must be finite and non-negative")
            return
        if type(deferred_start) is not bool:
            self._disable("deferred_start must be boolean")
            return
        try:
            self._interval_statistics = StreamingIntervalStatistics(
                interval_bin_width_ms,
                interval_max_tracked_ms,
            )
        except Exception as exc:
            self._disable(f"invalid interval statistics configuration: {exc}")
            return

        try:
            candidate = Path(output_dir).expanduser().resolve(strict=False)
            # The built-in official roots are unconditional.  ``forbidden_roots``
            # may only add deployment-specific protected trees; it cannot relax
            # the package safety boundary.
            protected_roots = tuple(DEFAULT_FORBIDDEN_ROOTS) + tuple(forbidden_roots)
            resolved_roots = tuple(
                Path(root).expanduser().resolve(strict=False) for root in protected_roots
            )
            if any(_is_within(candidate, root) for root in resolved_roots):
                self._disable(f"output directory is inside a forbidden official root: {candidate}")
                return
        except Exception as exc:
            self._disable(f"recorder initialization failed: {exc}")
            return

        self._output_dir = candidate
        self._events_path = candidate / self.EVENTS_FILENAME
        self._summary_path = candidate / self.SUMMARY_FILENAME
        self._resolved_forbidden_roots = resolved_roots
        self._enabled = True
        if not deferred_start:
            self.start()

    @property
    def events_path(self) -> Optional[Path]:
        return self._events_path

    @property
    def summary_path(self) -> Optional[Path]:
        return self._summary_path

    def start(self) -> bool:
        """Create the output directory and begin accepting events.

        ``deferred_start=True`` allows a mission adapter to construct and
        validate a recorder before a mission is accepted without leaving empty
        run directories behind.  This method is idempotent after success.
        """

        with self._condition:
            if not self._enabled or self._closed:
                return False
            if self._started:
                return True
            candidate = self._output_dir
        try:
            assert candidate is not None
            candidate.mkdir(parents=True, exist_ok=True)
            candidate = candidate.resolve(strict=True)
            if any(_is_within(candidate, root) for root in self._resolved_forbidden_roots):
                raise ValueError(
                    f"output directory resolves inside a forbidden official root: {candidate}"
                )
            if not candidate.is_dir():
                raise ValueError(f"output path is not a directory: {candidate}")
        except Exception as exc:
            with self._condition:
                self._disable_locked(f"recorder start failed: {exc}")
            return False

        with self._condition:
            if not self._enabled or self._closed:
                return False
            if self._started:
                return True
            self._output_dir = candidate
            self._events_path = candidate / self.EVENTS_FILENAME
            self._summary_path = candidate / self.SUMMARY_FILENAME
            self._accepting_events = True
            self._started = True
            self._thread = threading.Thread(
                target=self._writer_loop,
                name=f"flight-recorder-{self._run_id[:12]}",
                daemon=True,
            )
            self._thread.start()
        return True

    def record_interval(self, kind: str, interval_sec: float, *, armed: bool) -> bool:
        """Record one exact loop or setpoint interval without filesystem I/O."""

        with self._condition:
            if (
                not self._enabled
                or not self._started
                or not self._accepting_events
                or self._closed
            ):
                self._rejected_events += 1
                return False
            statistics = self._interval_statistics
            now = time.monotonic()
            if armed:
                if self._armed_since_monotonic is None:
                    self._armed_since_monotonic = now
                record_armed = (now - self._armed_since_monotonic) >= self._armed_warmup_sec
                if not record_armed:
                    self._armed_warmup_excluded += 1
            else:
                record_armed = False
                self._armed_since_monotonic = None
        assert statistics is not None
        accepted = statistics.add(kind, interval_sec, armed=record_armed)
        if not accepted:
            with self._condition:
                self._last_error = "interval rejected: {}".format(statistics.last_error)
        return accepted

    def interval_statistics(self) -> Dict[str, Any]:
        """Return the schema-v2 conservative streaming timing contract."""

        with self._condition:
            statistics = self._interval_statistics
            warmup_sec = self._armed_warmup_sec
            warmup_excluded = self._armed_warmup_excluded
        if statistics is None:
            summary = _empty_interval_statistics(valid=False)
        else:
            summary = statistics.summary()
        summary["armed_warmup_sec"] = warmup_sec
        summary["armed_warmup_excluded_samples"] = warmup_excluded
        return summary

    def interval_counters(self) -> Dict[str, Any]:
        """Return a constant-time timing-health snapshot."""

        statistics = self._interval_statistics
        if statistics is None:
            return {
                "valid": False,
                "rejected_samples": 0,
                "overflowed_series": [],
                "interval_samples": 0,
                "above_range_samples": 0,
            }
        return statistics.counters()

    @property
    def started(self) -> bool:
        """Return start state without constructing percentile statistics."""

        with self._condition:
            return bool(self._started and not self._closed)

    @property
    def accepting_intervals(self) -> bool:
        """Return whether a control-loop interval can be accepted right now."""

        with self._condition:
            return bool(
                self._enabled
                and self._started
                and self._accepting_events
                and not self._closed
            )

    def status(self) -> RecorderStatus:
        """Return recorder counters without waiting for disk I/O."""

        timing = self.interval_counters()
        with self._condition:
            thread = self._thread
            return RecorderStatus(
                enabled=self._enabled,
                accepting_events=self._accepting_events,
                queue_depth=len(self._queue),
                capacity=self._capacity,
                enqueued_events=self._enqueued_events,
                written_events=self._written_events,
                dropped_events=self._dropped_events,
                rejected_events=self._rejected_events,
                write_errors=self._write_errors,
                summary_requested=self._summary_requested,
                summary_written=self._summary_written,
                writer_alive=bool(thread is not None and thread.is_alive()),
                closed=self._closed,
                started=self._started,
                timing_valid=bool(timing["valid"]),
                interval_samples=int(timing["interval_samples"]),
                interval_rejections=int(timing["rejected_samples"]),
                interval_overflowed_series=tuple(timing["overflowed_series"]),
                last_error=self._last_error,
            )

    def record_event(
        self,
        *,
        sim_time: Optional[float] = None,
        wall_time: Optional[float] = None,
        state: Any = None,
        pose: Any = None,
        target: Any = None,
        mode: Optional[str] = None,
        armed: Optional[bool] = None,
        landed: Optional[bool] = None,
        command: Optional[str] = None,
        disposition: Optional[str] = None,
        reason: Optional[str] = None,
        event_type: str = "tick",
        extra: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Queue one event and return immediately.

        When the queue is full, the oldest not-yet-written event is discarded
        so that the newest safety transition remains observable.  The method
        returns ``False`` on a disabled/closed recorder or invalid payload and
        never raises an operational exception.
        """

        try:
            with self._condition:
                if not self._enabled or not self._accepting_events or self._closed:
                    self._rejected_events += 1
                    return False
                sequence = self._sequence
                self._sequence += 1

            event = _make_payload(
                run_id=self._run_id,
                sequence=sequence,
                event_type=event_type,
                sim_time=sim_time,
                wall_time=wall_time,
                state=state,
                pose=pose,
                target=target,
                mode=mode,
                armed=armed,
                landed=landed,
                command=command,
                disposition=disposition,
                reason=reason,
                extra=extra,
            )
            encoded = _encode_json_line(event)
            if len(encoded) > self._max_event_bytes:
                raise ValueError(
                    f"event is {len(encoded)} bytes, above max_event_bytes={self._max_event_bytes}"
                )

            with self._condition:
                # A terminal request may have raced serialization.
                if not self._enabled or not self._accepting_events or self._closed:
                    self._rejected_events += 1
                    return False
                if len(self._queue) >= self._capacity:
                    self._queue.popleft()
                    self._dropped_events += 1
                self._queue.append((event, encoded))
                self._enqueued_events += 1
                self._condition.notify()
            return True
        except Exception as exc:
            self._note_rejection(f"event rejected: {exc}")
            return False

    def write_terminal_summary(
        self,
        *,
        sim_time: Optional[float] = None,
        wall_time: Optional[float] = None,
        state: Any = None,
        pose: Any = None,
        target: Any = None,
        mode: Optional[str] = None,
        armed: Optional[bool] = None,
        landed: Optional[bool] = None,
        command: Optional[str] = None,
        disposition: Optional[str] = None,
        reason: Optional[str] = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> bool:
        """Latch and asynchronously write the first terminal summary.

        The call performs no filesystem I/O.  Pending events are appended before
        the writer atomically installs ``mission_summary.json``.
        """

        try:
            summary = _make_payload(
                run_id=self._run_id,
                sequence=self._sequence,
                event_type="terminal_summary",
                sim_time=sim_time,
                wall_time=wall_time,
                state=state,
                pose=pose,
                target=target,
                mode=mode,
                armed=armed,
                landed=landed,
                command=command,
                disposition=disposition,
                reason=reason,
                extra=extra,
            )
            # Validate before latching the recorder.
            encoded = _encode_json(summary)
            if len(encoded) > self._max_event_bytes:
                raise ValueError(
                    f"summary is {len(encoded)} bytes, above max_event_bytes={self._max_event_bytes}"
                )
            with self._condition:
                if (
                    not self._enabled
                    or self._closed
                    or self._summary_requested
                    or not self._accepting_events
                ):
                    self._rejected_events += 1
                    return False
                self._accepting_events = False
                self._summary_requested = True
                self._summary_pending = summary
                self._condition.notify_all()
            return True
        except Exception as exc:
            self._note_rejection(f"summary rejected: {exc}")
            return False

    def flush(self, timeout: float = 1.0) -> bool:
        """Wait at most ``timeout`` seconds for queued work to reach disk."""

        if not math.isfinite(timeout) or timeout < 0.0:
            return False
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                summary_done = not self._summary_requested or self._summary_written
                if not self._queue and not self._writer_busy and summary_done:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._condition.wait(remaining)

    def close(self, timeout: float = 2.0) -> bool:
        """Request a clean drain and join the writer for a bounded interval."""

        if not math.isfinite(timeout) or timeout < 0.0:
            return False
        with self._condition:
            if self._closed:
                return True
            self._accepting_events = False
            self._stop_requested = True
            self._condition.notify_all()
            thread = self._thread
        if thread is None:
            with self._condition:
                self._closed = True
            return True
        thread.join(timeout)
        if thread.is_alive():
            self._set_error("writer did not stop before close timeout")
            return False
        return True

    def __enter__(self) -> "FlightRecorder":
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def _writer_loop(self) -> None:
        fd: Optional[int] = None
        last_fsync_at = time.monotonic()
        try:
            assert self._events_path is not None
            fd = os.open(
                str(self._events_path),
                os.O_WRONLY
                | os.O_CREAT
                | os.O_APPEND
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            while True:
                item: Optional[Tuple[Dict[str, Any], bytes]] = None
                summary: Optional[Dict[str, Any]] = None
                with self._condition:
                    while (
                        not self._queue
                        and self._summary_pending is None
                        and not self._stop_requested
                    ):
                        self._condition.wait(self._fsync_interval_sec)
                        if fd is not None and time.monotonic() - last_fsync_at >= self._fsync_interval_sec:
                            break

                    if self._queue:
                        item = self._queue.popleft()
                        self._writer_busy = True
                    elif self._summary_pending is not None:
                        summary = self._summary_pending
                        self._summary_pending = None
                        self._writer_busy = True
                    elif self._stop_requested:
                        break

                if item is not None:
                    _single_append_write(fd, item[1])
                    with self._condition:
                        self._written_events += 1
                        self._writer_busy = False
                        self._condition.notify_all()
                elif summary is not None:
                    os.fsync(fd)
                    last_fsync_at = time.monotonic()
                    extra = summary.setdefault("extra", {})
                    if not isinstance(extra, dict):
                        raise ValueError("terminal summary extra payload is not a mapping")
                    # The recorder-owned timing result is authoritative.  Do not
                    # permit a caller-supplied payload to mask overflow or bad
                    # samples during qualification.
                    timing = self.interval_statistics()
                    extra["interval_statistics"] = timing
                    summary["recorder"] = self._summary_counters(timing)
                    assert self._summary_path is not None
                    _atomic_write_json(self._summary_path, summary)
                    with self._condition:
                        self._summary_written = True
                        self._writer_busy = False
                        self._condition.notify_all()
                elif fd is not None and time.monotonic() - last_fsync_at >= self._fsync_interval_sec:
                    os.fsync(fd)
                    last_fsync_at = time.monotonic()
        except Exception as exc:
            with self._condition:
                self._write_errors += 1
                self._last_error = f"writer failed: {exc}"
                self._dropped_events += len(self._queue)
                self._queue.clear()
                self._summary_pending = None
                self._writer_busy = False
                self._accepting_events = False
                self._enabled = False
                self._condition.notify_all()
        finally:
            if fd is not None:
                try:
                    os.fsync(fd)
                except Exception as exc:
                    self._set_error(f"final event fsync failed: {exc}", count_write_error=True)
                try:
                    os.close(fd)
                except Exception as exc:
                    self._set_error(f"event file close failed: {exc}", count_write_error=True)
            with self._condition:
                self._writer_busy = False
                self._closed = True
                self._condition.notify_all()

    def _summary_counters(self, timing: Mapping[str, Any]) -> Dict[str, Any]:
        with self._condition:
            return {
                "enqueued_events": self._enqueued_events,
                "written_events": self._written_events,
                "dropped_events": self._dropped_events,
                "rejected_events": self._rejected_events,
                "write_errors": self._write_errors,
                "timing_valid": timing["valid"],
                "interval_samples": sum(
                    int(timing["full"][kind]["count"]) for kind in _INTERVAL_KINDS
                ),
                "interval_rejections": timing["rejected_samples"],
                "interval_overflowed_series": timing["overflowed_series"],
                "last_error": self._last_error,
            }

    def _disable(self, reason: str) -> None:
        # Initialization is single-threaded, so acquiring the condition here is
        # unnecessary and would complicate validation failure paths.
        self._disable_locked(reason)

    def _disable_locked(self, reason: str) -> None:
        self._enabled = False
        self._accepting_events = False
        self._closed = True
        self._last_error = str(reason)

    def _note_rejection(self, reason: str) -> None:
        with self._condition:
            self._rejected_events += 1
            self._last_error = str(reason)

    def _set_error(self, reason: str, *, count_write_error: bool = False) -> None:
        with self._condition:
            if count_write_error:
                self._write_errors += 1
            self._last_error = str(reason)
            self._condition.notify_all()


def _is_within(candidate: Path, root: Path) -> bool:
    return candidate == root or root in candidate.parents


def _interval_summary(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "max_ms": None}
    ordered = sorted(float(value) * 1000.0 for value in values)

    def percentile(fraction: float) -> float:
        index = min(
            len(ordered) - 1,
            max(0, int(math.ceil(fraction * len(ordered))) - 1),
        )
        return ordered[index]

    return {
        "count": len(ordered),
        "p50_ms": percentile(0.50),
        "p95_ms": percentile(0.95),
        "max_ms": ordered[-1],
    }


def _empty_interval_statistics(*, valid: bool) -> Dict[str, Any]:
    return {
        "valid": valid,
        "method": "streaming_fixed_histogram_upper_bound_v1",
        "bin_width_ms": DEFAULT_INTERVAL_BIN_WIDTH_MS,
        "max_tracked_ms": DEFAULT_INTERVAL_MAX_TRACKED_MS,
        "max_samples_per_series": None,
        "rejected_samples": 0,
        "overflowed_series": [],
        "full": {kind: _interval_summary(()) for kind in _INTERVAL_KINDS},
        "armed": {kind: _interval_summary(()) for kind in _INTERVAL_KINDS},
        "above_range_samples": {
            scope: {kind: 0 for kind in _INTERVAL_KINDS}
            for scope in _INTERVAL_SCOPES
        },
    }


def write_run_manifest(
    output_dir: os.PathLike,
    manifest: Mapping[str, Any],
    *,
    allowed_root: Optional[os.PathLike] = None,
    filename: str = "run_manifest.json",
    overwrite: bool = False,
    forbidden_roots: Sequence[os.PathLike] = DEFAULT_FORBIDDEN_ROOTS,
) -> Path:
    """Synchronously validate and atomically persist an auditable run manifest.

    The default is create-once so a reused run directory cannot silently
    replace its provenance.  ``allowed_root`` should be supplied by production
    callers to confine manifests to the team's output tree.
    """

    if not isinstance(manifest, Mapping):
        raise ValueError("manifest must be a mapping")
    if not isinstance(filename, str) or not filename or Path(filename).name != filename:
        raise ValueError("manifest filename must be a non-empty basename")
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be boolean")

    candidate = Path(output_dir).expanduser().resolve(strict=False)
    protected_roots = tuple(DEFAULT_FORBIDDEN_ROOTS) + tuple(forbidden_roots)
    resolved_roots = tuple(
        Path(root).expanduser().resolve(strict=False) for root in protected_roots
    )
    if any(_is_within(candidate, root) for root in resolved_roots):
        raise ValueError(f"manifest output is inside a forbidden official root: {candidate}")
    resolved_allowed: Optional[Path] = None
    if allowed_root is not None:
        resolved_allowed = Path(allowed_root).expanduser().resolve(strict=False)
        if not _is_within(candidate, resolved_allowed):
            raise ValueError(
                f"manifest output is outside allowed root {resolved_allowed}: {candidate}"
            )

    payload = dict(manifest)
    payload.setdefault("manifest_schema_version", MANIFEST_SCHEMA_VERSION)
    # Validate JSON before making any persistent directory.
    _encode_json(payload)

    candidate.mkdir(parents=True, exist_ok=True)
    candidate = candidate.resolve(strict=True)
    if any(_is_within(candidate, root) for root in resolved_roots):
        raise ValueError(
            f"manifest output resolves inside a forbidden official root: {candidate}"
        )
    if resolved_allowed is not None:
        resolved_allowed = resolved_allowed.resolve(strict=False)
        if not _is_within(candidate, resolved_allowed):
            raise ValueError(
                f"manifest output resolves outside allowed root {resolved_allowed}: {candidate}"
            )
    if not candidate.is_dir():
        raise ValueError(f"manifest output path is not a directory: {candidate}")

    path = candidate / filename
    if overwrite:
        _atomic_write_json(path, payload)
    else:
        _atomic_create_json(path, payload)
    return path


def _state_value(value: Any) -> Optional[str]:
    if value is None:
        return None
    enum_value = getattr(value, "value", value)
    return str(enum_value)


def _pose_value(value: Any) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) not in (3, 4):
            raise ValueError("pose sequence must contain x, y, z[, yaw]")
        result = {"x": value[0], "y": value[1], "z": value[2]}
        if len(value) == 4:
            result["yaw"] = value[3]
        return result
    if all(hasattr(value, name) for name in ("x", "y", "z")):
        result = {"x": value.x, "y": value.y, "z": value.z}
        if hasattr(value, "yaw"):
            result["yaw"] = value.yaw
        return result
    position = getattr(value, "position", None)
    if position is not None and all(hasattr(position, name) for name in ("x", "y", "z")):
        return {"x": position.x, "y": position.y, "z": position.z}
    raise ValueError("pose must be a mapping, xyz sequence, or object with xyz fields")


def _optional_float(value: Optional[float], field: str) -> Optional[float]:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _make_payload(
    *,
    run_id: str,
    sequence: int,
    event_type: str,
    sim_time: Optional[float],
    wall_time: Optional[float],
    state: Any,
    pose: Any,
    target: Any,
    mode: Optional[str],
    armed: Optional[bool],
    landed: Optional[bool],
    command: Optional[str],
    disposition: Optional[str],
    reason: Optional[str],
    extra: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "sequence": int(sequence),
        "event_type": str(event_type),
        "sim_time": _optional_float(sim_time, "sim_time"),
        "wall_time": _optional_float(wall_time, "wall_time"),
        "state": _state_value(state),
        "pose": _pose_value(pose),
        "target": _pose_value(target),
        "mode": None if mode is None else str(mode),
        "armed": None if armed is None else bool(armed),
        "landed": None if landed is None else bool(landed),
        "command": None if command is None else str(command),
        "disposition": None if disposition is None else str(disposition),
        "reason": None if reason is None else str(reason),
    }
    if extra is not None:
        payload["extra"] = dict(extra)
    return payload


def _encode_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _encode_json_line(payload: Mapping[str, Any]) -> bytes:
    return _encode_json(payload) + b"\n"


def _single_append_write(fd: int, encoded: bytes) -> None:
    written = os.write(fd, encoded)
    if written != len(encoded):
        raise OSError(f"partial atomic append: wrote {written} of {len(encoded)} bytes")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = _encode_json(payload) + b"\n"
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    fd: Optional[int] = None
    try:
        fd = os.open(
            str(temporary),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        offset = 0
        while offset < len(encoded):
            count = os.write(fd, encoded[offset:])
            if count <= 0:
                raise OSError("summary write made no progress")
            offset += count
        os.fsync(fd)
        os.close(fd)
        fd = None
        os.replace(str(temporary), str(path))
        directory_fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def _atomic_create_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically create ``path`` without replacing an existing manifest."""

    encoded = _encode_json(payload) + b"\n"
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}")
    fd: Optional[int] = None
    try:
        fd = os.open(
            str(temporary),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        offset = 0
        while offset < len(encoded):
            count = os.write(fd, encoded[offset:])
            if count <= 0:
                raise OSError("manifest write made no progress")
            offset += count
        os.fsync(fd)
        os.close(fd)
        fd = None
        # Hard-link installation gives create-if-absent semantics.  It cannot
        # follow or replace a pre-existing final symlink/file.
        os.link(str(temporary), str(path))
        temporary.unlink()
        directory_fd = os.open(str(path.parent), os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            temporary.unlink()
        except OSError:
            pass
        raise
