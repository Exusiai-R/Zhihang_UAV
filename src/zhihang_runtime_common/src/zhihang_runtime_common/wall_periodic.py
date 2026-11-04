"""Bounded, non-catching-up periodic work on a monotonic wall clock."""

import math
import threading
import time
from typing import Callable, Optional


class WallPeriodicTask:
    """Run one callback periodically without depending on ROS simulation time.

    A delayed callback skips elapsed periods instead of issuing a catch-up
    burst.  Callback exceptions stop the task and are delivered to ``on_error``
    at most once.  ``close`` is idempotent and never joins the calling thread.
    """

    def __init__(
        self,
        period_sec: float,
        callback: Callable[[], None],
        *,
        name: str,
        on_error: Optional[Callable[[BaseException], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(period_sec, bool)
            or not isinstance(period_sec, (int, float))
            or not math.isfinite(float(period_sec))
            or float(period_sec) <= 0.0
        ):
            raise ValueError("period_sec must be positive and finite")
        if not callable(callback):
            raise TypeError("callback must be callable")
        if on_error is not None and not callable(on_error):
            raise TypeError("on_error must be callable")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if not callable(clock):
            raise TypeError("clock must be callable")

        self.period_sec = float(period_sec)
        self.callback = callback
        self.on_error = on_error
        self.clock = clock
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._started = False
        self._closed = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(
            target=self._run,
            name=str(name),
            daemon=True,
        )

    @property
    def error(self) -> Optional[BaseException]:
        with self._lock:
            return self._error

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> bool:
        """Start once; return ``False`` if already started or closed."""

        with self._lock:
            if self._started or self._closed:
                return False
            self._started = True
            self._thread.start()
            return True

    def request_stop(self) -> None:
        self.stop_event.set()

    def close(self, timeout_sec: float = 2.0) -> bool:
        """Request stop and wait boundedly; return whether it is stopped."""

        if (
            isinstance(timeout_sec, bool)
            or not isinstance(timeout_sec, (int, float))
            or not math.isfinite(float(timeout_sec))
            or float(timeout_sec) < 0.0
        ):
            raise ValueError("timeout_sec must be finite and non-negative")
        with self._lock:
            self._closed = True
            started = self._started
        self.stop_event.set()
        if not started:
            return True
        if threading.current_thread() is self._thread:
            return False
        self._thread.join(timeout=float(timeout_sec))
        return not self._thread.is_alive()

    def _record_error(self, error: BaseException) -> None:
        with self._lock:
            if self._error is not None:
                return
            self._error = error
        if self.on_error is not None:
            try:
                self.on_error(error)
            except BaseException:
                # The original callback failure remains the authoritative
                # error; an error reporter must never restart the task.
                pass

    def _run(self) -> None:
        try:
            deadline = float(self.clock()) + self.period_sec
            while not self.stop_event.is_set():
                now = float(self.clock())
                if not math.isfinite(now):
                    raise RuntimeError("wall clock returned a non-finite value")
                if self.stop_event.wait(max(0.0, deadline - now)):
                    break
                self.callback()
                completed = float(self.clock())
                if not math.isfinite(completed):
                    raise RuntimeError("wall clock returned a non-finite value")
                elapsed_periods = max(
                    1,
                    int(math.floor((completed - deadline) / self.period_sec)) + 1,
                )
                deadline += elapsed_periods * self.period_sec
        except BaseException as error:
            self._record_error(error)
            self.stop_event.set()
