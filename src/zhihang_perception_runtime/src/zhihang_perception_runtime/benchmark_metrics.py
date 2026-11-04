"""Wall-clock acceptance metrics for a perception status stream."""

import math
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


DEFAULT_THRESHOLDS = {
    "output_fps_p10_min": 3.0,
    "frame_age_ms_p95_max": 500.0,
    "queue_depth_max": 1,
    "rss_growth_mib_max": 50.0,
    "ready_fraction_min": 0.99,
}


def percentile(values: Sequence[float], fraction: float) -> float:
    normalized = sorted(float(value) for value in values)
    if not normalized:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("percentile fraction must be in [0, 1]")
    if not all(math.isfinite(value) for value in normalized):
        raise ValueError("percentile values must be finite")
    position = fraction * float(len(normalized) - 1)
    left = int(math.floor(position))
    right = int(math.ceil(position))
    if left == right:
        return normalized[left]
    ratio = position - float(left)
    return normalized[left] * (1.0 - ratio) + normalized[right] * ratio


def _numbers(samples: Sequence[Mapping], key: str) -> List[float]:
    values = []
    for sample in samples:
        value = float(sample[key])
        if not math.isfinite(value):
            raise ValueError("{} contains a non-finite value".format(key))
        values.append(value)
    return values


def summarize(samples: Iterable[Mapping], duration_wall_sec: float) -> Dict:
    items = tuple(samples)
    if not items:
        raise ValueError("at least one status sample is required")
    duration = float(duration_wall_sec)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration_wall_sec must be positive and finite")

    output_fps = _numbers(items, "output_fps")
    input_fps = _numbers(items, "input_fps")
    inference_ms = _numbers(items, "inference_ms")
    frame_age_ms = _numbers(items, "frame_age_ms")
    rss_mib = _numbers(items, "rss_mib")
    ready_count = sum(bool(sample["ready"]) for sample in items)
    errors = sorted({str(sample.get("last_error", "")) for sample in items
                     if str(sample.get("last_error", ""))})
    model_hashes = sorted({str(sample.get("model_sha256", "")) for sample in items})

    return {
        "duration_wall_sec": duration,
        "sample_count": len(items),
        "ready_fraction": float(ready_count) / float(len(items)),
        "input_fps_median": percentile(input_fps, 0.5),
        "input_fps_p10": percentile(input_fps, 0.1),
        "output_fps_median": percentile(output_fps, 0.5),
        "output_fps_p10": percentile(output_fps, 0.1),
        "inference_ms_median": percentile(inference_ms, 0.5),
        "inference_ms_p95": percentile(inference_ms, 0.95),
        "frame_age_ms_median": percentile(frame_age_ms, 0.5),
        "frame_age_ms_p95": percentile(frame_age_ms, 0.95),
        "queue_depth_max": max(int(sample["queue_depth"]) for sample in items),
        "rss_mib_start": rss_mib[0],
        "rss_mib_end": rss_mib[-1],
        "rss_mib_max": max(rss_mib),
        "rss_growth_mib": rss_mib[-1] - rss_mib[0],
        "dropped_stale_delta": (
            int(items[-1]["dropped_stale_frames"])
            - int(items[0]["dropped_stale_frames"])),
        "overwritten_delta": (
            int(items[-1]["overwritten_frames"])
            - int(items[0]["overwritten_frames"])),
        "conversion_errors_max": max(int(sample["conversion_errors"]) for sample in items),
        "timestamp_regressions_max": max(
            int(sample["timestamp_regressions"]) for sample in items),
        "worker_alive_all": all(bool(sample["worker_alive"]) for sample in items),
        "last_errors": errors,
        "model_sha256_values": model_hashes,
    }


def evaluate(summary: Mapping, thresholds: Mapping = DEFAULT_THRESHOLDS) \
        -> Tuple[bool, Tuple[str, ...]]:
    failures = []
    checks = (
        (float(summary["output_fps_p10"]) >= float(thresholds["output_fps_p10_min"]),
         "output_fps_p10 below threshold"),
        (float(summary["frame_age_ms_p95"]) <= float(thresholds["frame_age_ms_p95_max"]),
         "frame_age_ms_p95 above threshold"),
        (int(summary["queue_depth_max"]) <= int(thresholds["queue_depth_max"]),
         "queue_depth exceeded one"),
        (float(summary["rss_growth_mib"]) <= float(thresholds["rss_growth_mib_max"]),
         "RSS growth exceeded threshold"),
        (float(summary["ready_fraction"]) >= float(thresholds["ready_fraction_min"]),
         "ready fraction below threshold"),
        (int(summary["conversion_errors_max"]) == 0,
         "image conversion errors occurred"),
        (int(summary["timestamp_regressions_max"]) == 0,
         "image timestamp regressions occurred"),
        (bool(summary["worker_alive_all"]), "worker was not continuously alive"),
        (not summary["last_errors"], "runtime reported errors"),
        (len(summary["model_sha256_values"]) == 1, "model SHA changed during run"),
    )
    for passed, description in checks:
        if not passed:
            failures.append(description)
    return not failures, tuple(failures)
