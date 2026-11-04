"""Validated, ROS-independent configuration for the three-source runtime."""

from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple


@dataclass(frozen=True)
class RuntimeSourceConfig:
    uav_id: str
    image_topic: str
    camera_info_topic: str
    detections_topic: str
    ready_topic: str
    status_topic: str
    expected_camera_frame: str = "camera_link"
    debug_image_topic: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]):
        if not isinstance(value, Mapping):
            raise TypeError("each runtime source must be a mapping")
        required = (
            "uav_id",
            "image_topic",
            "camera_info_topic",
            "detections_topic",
            "ready_topic",
            "status_topic",
        )
        normalized = {}
        for key in required:
            item = str(value.get(key, "")).strip()
            if not item:
                raise ValueError("runtime source {!r} must be non-empty".format(key))
            normalized[key] = item
        frame = str(value.get("expected_camera_frame", "camera_link")).strip().lstrip("/")
        if not frame:
            raise ValueError("expected_camera_frame must be non-empty")
        debug_topic = str(value.get(
            "debug_image_topic",
            "/team/qualification/{}/inference_image/compressed".format(
                normalized["uav_id"]),
        )).strip()
        if not debug_topic:
            raise ValueError("debug_image_topic must be non-empty")
        return cls(
            expected_camera_frame=frame,
            debug_image_topic=debug_topic,
            **normalized
        )


def validate_runtime_sources(values: Iterable[Mapping[str, object]]) \
        -> Tuple[RuntimeSourceConfig, RuntimeSourceConfig, RuntimeSourceConfig]:
    """Return exactly three sources and reject ambiguous ROS interfaces."""

    sources = tuple(RuntimeSourceConfig.from_mapping(value) for value in values)
    if len(sources) != 3:
        raise ValueError("central runtime requires exactly three sources")
    for attribute in (
        "uav_id",
        "image_topic",
        "camera_info_topic",
        "detections_topic",
        "ready_topic",
        "status_topic",
        "debug_image_topic",
    ):
        items = tuple(getattr(source, attribute) for source in sources)
        if len(set(items)) != len(items):
            raise ValueError("runtime source {} values must be unique".format(attribute))
    if set(source.uav_id for source in sources) != {"uav0", "uav1", "uav2"}:
        raise ValueError("central runtime source IDs must be uav0, uav1, and uav2")
    return sources  # type: ignore[return-value]


def validate_debug_recording(enabled: bool, authorization: str, jpeg_quality: int):
    """Fail closed unless development-only image recording is explicit."""

    enabled = bool(enabled)
    quality = int(jpeg_quality)
    if enabled and str(authorization) != "RECORD_DEVELOPMENT_ONLY":
        raise ValueError(
            "debug image publication requires RECORD_DEVELOPMENT_ONLY authorization")
    if not 1 <= quality <= 100:
        raise ValueError("jpeg_quality must be in [1, 100]")
    return enabled, quality
