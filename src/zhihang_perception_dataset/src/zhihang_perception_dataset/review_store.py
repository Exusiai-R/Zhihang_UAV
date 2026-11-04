"""Durable, append-only storage primitives for manual dataset review."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


REVIEW_STATUSES = (
    "pending",
    "approved",
    "corrected",
    "negative_confirmed",
    "rejected",
    "second_review",
)


class ReviewError(ValueError):
    """Raised when a review request is invalid."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.{}.tmp".format(path.name, os.getpid()))
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    result = []
    with path.open(encoding="utf-8") as stream:
        for ordinal, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as exc:
                raise ReviewError("{}:{} is invalid JSON: {}".format(path, ordinal, exc))
            if not isinstance(value, dict):
                raise ReviewError("{}:{} must contain an object".format(path, ordinal))
            result.append(value)
    return result


def item_key(item_id: str) -> str:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()


def _finite(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        raise ReviewError("box coordinates must be numeric")
    if not math.isfinite(parsed):
        raise ReviewError("box coordinates must be finite")
    return parsed


def validate_boxes(boxes: Any, width: int, height: int,
                   class_count: int) -> List[Dict[str, Any]]:
    if not isinstance(boxes, list):
        raise ReviewError("boxes must be a list")
    normalized = []
    for ordinal, raw in enumerate(boxes):
        if not isinstance(raw, Mapping):
            raise ReviewError("box {} must be an object".format(ordinal))
        try:
            class_id = int(raw["class_id"])
        except (KeyError, TypeError, ValueError):
            raise ReviewError("box {} has an invalid class_id".format(ordinal))
        if class_id < 0 or class_id >= class_count:
            raise ReviewError("box {} class_id is out of range".format(ordinal))
        coords = raw.get("xyxy")
        if not isinstance(coords, Sequence) or isinstance(coords, (str, bytes)) or len(coords) != 4:
            raise ReviewError("box {} xyxy must have four values".format(ordinal))
        x1, y1, x2, y2 = (_finite(value) for value in coords)
        if not (0.0 <= x1 < x2 <= float(width) and
                0.0 <= y1 < y2 <= float(height)):
            raise ReviewError("box {} lies outside the image".format(ordinal))
        normalized.append({
            "class_id": class_id,
            "xyxy": [x1, y1, x2, y2],
        })
    return normalized


def xyxy_to_yolo(box: Mapping[str, Any], width: int, height: int) -> str:
    x1, y1, x2, y2 = (float(value) for value in box["xyxy"])
    cx = (x1 + x2) / (2.0 * width)
    cy = (y1 + y2) / (2.0 * height)
    bw = (x2 - x1) / width
    bh = (y2 - y1) / height
    return "{} {:.8f} {:.8f} {:.8f} {:.8f}".format(
        int(box["class_id"]), cx, cy, bw, bh)


class ReviewStore:
    """Loads review queues and stores decisions without touching source labels."""

    def __init__(self, workspace: Path, class_names: Sequence[str]) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.class_names = tuple(class_names)
        self.review_root = self.workspace / "review"
        self.decisions_root = self.review_root / "decisions"
        self.current_root = self.decisions_root / "current"
        self.history_path = self.decisions_root / "history.jsonl"
        queue_paths = sorted(self.review_root.glob("*/review_items.jsonl"))
        items: Dict[str, Dict[str, Any]] = {}
        for path in queue_paths:
            for item in read_jsonl(path):
                identifier = str(item.get("item_id", ""))
                if not identifier:
                    raise ReviewError("{} contains an item without item_id".format(path))
                if identifier in items:
                    raise ReviewError("duplicate review item_id: {}".format(identifier))
                item["_queue_path"] = str(path.relative_to(self.workspace))
                items[identifier] = item
        self.items = items

    def decision_path(self, item_id: str) -> Path:
        return self.current_root / (item_key(item_id) + ".json")

    def get_decision(self, item_id: str) -> Optional[Dict[str, Any]]:
        path = self.decision_path(item_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def materialize(self, item_id: str) -> Dict[str, Any]:
        if item_id not in self.items:
            raise ReviewError("unknown item_id")
        item = dict(self.items[item_id])
        decision = self.get_decision(item_id)
        item["decision"] = decision
        item["status"] = decision["status"] if decision else "pending"
        item["current_boxes"] = (
            decision["boxes"] if decision is not None
            else item.get("initial_boxes", [])
        )
        return item

    def list_items(self, source: str = "", status: str = "", reason: str = "",
                   class_id: Optional[int] = None, query: str = "") -> List[Dict[str, Any]]:
        values = []
        query = query.lower().strip()
        for identifier in sorted(self.items):
            item = self.materialize(identifier)
            if source and item.get("source") != source:
                continue
            if status and item["status"] != status:
                continue
            if reason and reason not in item.get("reasons", []):
                continue
            boxes = item.get("current_boxes", [])
            if class_id is not None and not any(
                    int(box.get("class_id", -1)) == class_id for box in boxes):
                continue
            if query and query not in identifier.lower():
                continue
            values.append(item)
        return values

    def save(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        item_id = str(payload.get("item_id", ""))
        if item_id not in self.items:
            raise ReviewError("unknown item_id")
        status = str(payload.get("status", ""))
        if status not in REVIEW_STATUSES or status == "pending":
            raise ReviewError("a saved decision must use a non-pending status")
        item = self.items[item_id]
        boxes = validate_boxes(
            payload.get("boxes", []),
            int(item["image_width"]),
            int(item["image_height"]),
            len(self.class_names),
        )
        if status == "negative_confirmed" and boxes:
            raise ReviewError("negative_confirmed decisions cannot contain boxes")
        decision = {
            "item_id": item_id,
            "status": status,
            "boxes": boxes,
            "note": str(payload.get("note", "")),
            "reviewer": str(payload.get("reviewer", "")).strip() or "local_reviewer",
            "updated_at_utc": utc_now(),
            "source_image_sha256": item["image_sha256"],
        }
        previous = self.get_decision(item_id)
        atomic_json(self.decision_path(item_id), decision)
        append_jsonl(self.history_path, {
            "event": "save",
            "at_utc": decision["updated_at_utc"],
            "item_id": item_id,
            "previous": previous,
            "decision": decision,
        })
        return decision

    def undo(self, item_id: str) -> Optional[Dict[str, Any]]:
        if item_id not in self.items:
            raise ReviewError("unknown item_id")
        events = [
            event for event in read_jsonl(self.history_path)
            if event.get("item_id") == item_id and event.get("event") in ("save", "undo")
        ]
        current = self.get_decision(item_id)
        previous = events[-1].get("previous") if events else None
        path = self.decision_path(item_id)
        if previous is None:
            if path.exists():
                path.unlink()
        else:
            atomic_json(path, previous)
        append_jsonl(self.history_path, {
            "event": "undo",
            "at_utc": utc_now(),
            "item_id": item_id,
            "previous": current,
            "decision": previous,
        })
        return previous

    def export(self) -> Dict[str, Any]:
        destination = self.review_root / "exports" / "current"
        temporary = destination.with_name(".current.{}.tmp".format(os.getpid()))
        if temporary.exists():
            import shutil
            shutil.rmtree(str(temporary))
        images = temporary / "images"
        labels = temporary / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        records = []
        counts = {status: 0 for status in REVIEW_STATUSES}
        for item_id in sorted(self.items):
            item = self.items[item_id]
            decision = self.get_decision(item_id)
            if decision is None:
                counts["pending"] += 1
                continue
            counts[decision["status"]] += 1
            if decision["status"] not in ("approved", "corrected", "negative_confirmed"):
                continue
            source = (self.workspace / item["image_path"]).resolve()
            if self.workspace not in source.parents:
                raise ReviewError("image path escapes workspace")
            output_name = item_key(item_id)[:16] + "_" + source.name
            output_image = images / output_name
            try:
                os.link(str(source), str(output_image))
            except OSError:
                import shutil
                shutil.copy2(str(source), str(output_image))
            label_path = labels / (Path(output_name).stem + ".txt")
            lines = [
                xyxy_to_yolo(box, int(item["image_width"]), int(item["image_height"]))
                for box in decision["boxes"]
            ]
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            records.append({
                "item_id": item_id,
                "image": "images/" + output_name,
                "label": "labels/" + label_path.name,
                "decision": decision,
            })
        append_path = temporary / "approved_manifest.jsonl"
        for record in records:
            append_jsonl(append_path, record)
        atomic_json(temporary / "export_report.json", {
            "generated_at_utc": utc_now(),
            "exported_images": len(records),
            "status_counts": counts,
            "class_names": list(self.class_names),
        })
        if destination.exists():
            import shutil
            shutil.rmtree(str(destination))
        os.replace(str(temporary), str(destination))
        return json.loads((destination / "export_report.json").read_text(encoding="utf-8"))
