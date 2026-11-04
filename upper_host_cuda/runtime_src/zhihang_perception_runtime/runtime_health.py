"""Thread-safe liveness and rate accounting for the ROS runtime adapter."""

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass(frozen=True)
class HealthSnapshot:
    ready: bool
    worker_alive: bool
    detector_ready: bool
    input_fps: float
    output_fps: float
    image_age_sec: Optional[float]
    camera_info_age_sec: Optional[float]
    output_age_sec: Optional[float]
    last_error: str


class RuntimeHealth:
    """Tracks wall-clock liveness without mixing it with ROS capture stamps."""

    def __init__(self, liveness_timeout_sec: float = 1.0,
                 rate_window_sec: float = 5.0) -> None:
        if not math.isfinite(liveness_timeout_sec) or liveness_timeout_sec <= 0.0:
            raise ValueError("liveness_timeout_sec must be positive and finite")
        if not math.isfinite(rate_window_sec) or rate_window_sec <= 0.0:
            raise ValueError("rate_window_sec must be positive and finite")
        self._timeout = float(liveness_timeout_sec)
        self._rate_window = float(rate_window_sec)
        self._lock = threading.Lock()
        self._image_events: Deque[float] = deque()
        self._output_events: Deque[float] = deque()
        self._last_image: Optional[float] = None
        self._last_camera_info: Optional[float] = None
        self._last_output: Optional[float] = None
        self._detector_ready = False
        self._worker_alive = False
        self._fatal = False
        self._last_error = ""

    @staticmethod
    def _normalize_now(now: Optional[float]) -> float:
        value = time.monotonic() if now is None else float(now)
        if not math.isfinite(value):
            raise ValueError("time value must be finite")
        return value

    def set_detector_ready(self, ready: bool) -> None:
        with self._lock:
            self._detector_ready = bool(ready)

    def set_worker_alive(self, alive: bool) -> None:
        with self._lock:
            self._worker_alive = bool(alive)

    def record_image(self, now: Optional[float] = None) -> None:
        value = self._normalize_now(now)
        with self._lock:
            self._last_image = value
            self._image_events.append(value)

    def record_camera_info(self, now: Optional[float] = None) -> None:
        value = self._normalize_now(now)
        with self._lock:
            self._last_camera_info = value

    def record_output(self, now: Optional[float] = None) -> None:
        value = self._normalize_now(now)
        with self._lock:
            self._last_output = value
            self._output_events.append(value)
            if not self._fatal:
                self._last_error = ""

    def set_error(self, message: str, fatal: bool = False) -> None:
        with self._lock:
            self._last_error = str(message)
            self._fatal = self._fatal or bool(fatal)

    @staticmethod
    def _rate(events: Deque[float], now: float, window: float) -> float:
        cutoff = now - window
        while events and events[0] < cutoff:
            events.popleft()
        if not events:
            return 0.0
        span = min(window, max(1.0, now - events[0]))
        return float(len(events)) / span

    def snapshot(self, now: Optional[float] = None) -> HealthSnapshot:
        value = self._normalize_now(now)
        with self._lock:
            image_age = None if self._last_image is None else max(0.0, value - self._last_image)
            camera_age = (None if self._last_camera_info is None
                          else max(0.0, value - self._last_camera_info))
            output_age = (
                None if self._last_output is None else max(0.0, value - self._last_output))
            ready = (
                self._detector_ready
                and self._worker_alive
                and not self._fatal
                and image_age is not None
                and camera_age is not None
                and output_age is not None
                and image_age <= self._timeout
                and camera_age <= self._timeout
                and output_age <= self._timeout
            )
            return HealthSnapshot(
                ready=ready,
                worker_alive=self._worker_alive,
                detector_ready=self._detector_ready,
                input_fps=self._rate(self._image_events, value, self._rate_window),
                output_fps=self._rate(self._output_events, value, self._rate_window),
                image_age_sec=image_age,
                camera_info_age_sec=camera_age,
                output_age_sec=output_age,
                last_error=self._last_error,
            )
