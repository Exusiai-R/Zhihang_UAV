#!/usr/bin/env python3
"""Build the compact review workspace and optionally remove verified old trees."""

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from zhihang_perception_dataset import MODEL_CLASSES
from zhihang_perception_dataset.review_store import atomic_json, append_jsonl


EXPECTED_ARCHIVE_SHA256 = "4bc862ea745dcd782c965bab64c8a0a07b844dbd8705defcfa2bd51a9c10ba8b"
SEED = 20260713
DELETE_RELATIVE_PATHS = (
    "output/datasets/zhihang_v1",
    "output/datasets/zhihang_smoke5",
    "output/datasets/zhihang_smoke5b",
    "output/datasets/zhihang_smoke100",
    "output/datasets/zhihang_smoke200",
    "output/datasets/zhihang_quota8",
    "output/upper_host_handoff/20260722T080447Z",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(source) != sha256(destination):
            raise RuntimeError("destination differs: {}".format(destination))
        return
    try:
        os.link(str(source), str(destination))
    except OSError:
        shutil.copy2(str(source), str(destination))


def link_tree(source, destination):
    if not source.exists():
        return
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            link_or_copy(path, target)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def yolo_to_boxes(path, width, height):
    boxes = []
    if not path.exists():
        raise RuntimeError("missing label: {}".format(path))
    for ordinal, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise RuntimeError("{}:{} malformed YOLO row".format(path, ordinal))
        class_id = int(parts[0])
        cx, cy, bw, bh = (float(value) for value in parts[1:])
        if class_id < 0 or class_id >= len(MODEL_CLASSES):
            raise RuntimeError("{}:{} class out of range".format(path, ordinal))
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        boxes.append({
            "class_id": class_id,
            "xyxy": [
                max(0.0, x1), max(0.0, y1),
                min(float(width), x2), min(float(height), y2),
            ],
        })
    return boxes


def choose_legacy_reviews(records):
    rng = random.Random(SEED)
    selected = defaultdict(set)
    by_class = defaultdict(list)
    by_run = defaultdict(list)
    negatives = []
    for record in records:
        sample_id = record["sample_id"]
        objects = record.get("objects", [])
        if record.get("annotation_status") == "flight_geometry_augmented_recovery":
            selected[sample_id].add("recovery_augmentation")
        if sample_id == "controlled_007827":
            selected[sample_id].add("known_suspected_missing_label")
        if not objects:
            negatives.append(record)
        for obj in objects:
            name = obj.get("model_name")
            if name in MODEL_CLASSES:
                by_class[name].append(record)
            box = obj.get("visible_box") or obj.get("amodal_box")
            if name in ("person_white", "person_red") and box and box[3] - box[1] < 32.0:
                selected[sample_id].add("small_person_under_32px")
            visibility = obj.get("visibility")
            if visibility is not None and float(visibility) < 0.5:
                selected[sample_id].add("occlusion_over_50pct")
        if record.get("source") == "flight":
            by_run[record.get("scenario_id", "unknown")].append(record)

    for class_name in MODEL_CLASSES:
        candidates = list({item["sample_id"]: item for item in by_class[class_name]}.values())
        rng.shuffle(candidates)
        if len(candidates) < 100:
            raise RuntimeError("fewer than 100 legacy samples for {}".format(class_name))
        for record in candidates[:100]:
            selected[record["sample_id"]].add("class_sample:" + class_name)
    for run_id, candidates in sorted(by_run.items()):
        candidates = list({item["sample_id"]: item for item in candidates}.values())
        rng.shuffle(candidates)
        if len(candidates) < 100:
            raise RuntimeError("fewer than 100 legacy samples for {}".format(run_id))
        for record in candidates[:100]:
            selected[record["sample_id"]].add("flight_run_sample:" + run_id)
    rng.shuffle(negatives)
    if len(negatives) < 200:
        raise RuntimeError("fewer than 200 legacy negative samples")
    for record in negatives[:200]:
        selected[record["sample_id"]].add("negative_sample")
    return selected


def split_index(base):
    result = {}
    for split in ("train", "val", "test"):
        for path in (base / "images" / split).glob("*.jpg"):
            if path.stem in result:
                raise RuntimeError("sample occurs in more than one split: {}".format(path.stem))
            result[path.stem] = split
    return result


def build_base(old_base, stage):
    destination = stage / "base8"
    for split in ("train", "val", "test"):
        link_tree(old_base / "images" / split, destination / "images" / split)
        link_tree(old_base / "labels_model8" / split, destination / "labels" / split)
    link_or_copy(
        old_base / "metadata" / "frames.jsonl",
        destination / "metadata" / "frames.jsonl",
    )
    yaml_lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    yaml_lines.extend("  {}: {}".format(index, name)
                      for index, name in enumerate(MODEL_CLASSES))
    (destination / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")


def build_legacy_queue(old_base, stage):
    records = read_jsonl(old_base / "metadata" / "frames.jsonl")
    by_id = {record["sample_id"]: record for record in records}
    splits = split_index(old_base)
    selected = choose_legacy_reviews(records)
    destination = stage / "review" / "legacy_auto_labels"
    queue_path = destination / "review_items.jsonl"
    for sample_id in sorted(selected):
        record = by_id[sample_id]
        split = splits[sample_id]
        source_image = old_base / "images" / split / (sample_id + ".jpg")
        source_label = old_base / "labels_model8" / split / (sample_id + ".txt")
        target_image = destination / "images" / (sample_id + ".jpg")
        target_label = destination / "original_labels" / (sample_id + ".txt")
        link_or_copy(source_image, target_image)
        link_or_copy(source_label, target_label)
        width = int(record["image_width"])
        height = int(record["image_height"])
        append_jsonl(queue_path, {
            "item_id": "legacy:" + sample_id,
            "sample_id": sample_id,
            "source": "legacy_auto_labels",
            "split": split,
            "image_path": str(target_image.relative_to(stage)),
            "original_label_path": str(target_label.relative_to(stage)),
            "image_sha256": record["image_sha256"],
            "image_width": width,
            "image_height": height,
            "reasons": sorted(selected[sample_id]),
            "initial_boxes": yolo_to_boxes(source_label, width, height),
            "proposal_boxes": [],
            "prediction_boxes": [],
            "status": "pending",
        })
    return len(selected)


def build_official_queue(handoff, stage):
    destination = stage / "review" / "official_flight_20260722"
    predictions = read_jsonl(handoff / "review_metadata.jsonl")
    proposals = read_jsonl(handoff / "truth_proposals.jsonl")
    prediction_by_image = {item["image"]: item for item in predictions}
    proposal_by_image = {item["image"]: item for item in proposals}
    if set(prediction_by_image) != set(proposal_by_image):
        raise RuntimeError("official prediction and proposal image sets differ")
    empty = [
        image for image, proposal in proposal_by_image.items()
        if not proposal.get("objects")
    ]
    rng = random.Random(SEED)
    rng.shuffle(empty)
    negative_candidates = set(empty[:200])
    for relative in sorted(proposal_by_image):
        source_image = handoff / relative
        target_image = destination / relative
        link_or_copy(source_image, target_image)
        prediction = prediction_by_image[relative]
        proposal = proposal_by_image[relative]
        reasons = []
        if proposal.get("objects"):
            reasons.append("truth_proposal")
        if prediction.get("detections"):
            reasons.append("old_model_prediction")
        if relative in negative_candidates:
            reasons.append("negative_candidate")
        if not reasons:
            reasons.append("untriaged_flight_frame")
        append_jsonl(destination / "review_items.jsonl", {
            "item_id": "official_flight_20260722:" + relative,
            "sample_id": Path(relative).stem,
            "source": "official_flight_20260722",
            "split": "unassigned",
            "uav_id": proposal["uav_id"],
            "stamp_ns": proposal["stamp_ns"],
            "image_path": str(target_image.relative_to(stage)),
            "original_label_path": None,
            "image_sha256": prediction["image_sha256"],
            "image_width": int(prediction["image_width"]),
            "image_height": int(prediction["image_height"]),
            "reasons": reasons,
            "initial_boxes": [
                {"class_id": int(obj["class_id"]), "xyxy": obj["xyxy"]}
                for obj in proposal.get("objects", [])
            ],
            "proposal_boxes": [
                {"class_id": int(obj["class_id"]), "xyxy": obj["xyxy"]}
                for obj in proposal.get("objects", [])
            ],
            "prediction_boxes": [
                {
                    "class_id": int(obj["class_id"]),
                    "confidence": float(obj["confidence"]),
                    "xyxy": obj["xyxy"],
                }
                for obj in prediction.get("detections", [])
            ],
            "status": "pending",
        })
    link_tree(handoff / "label_proposals", destination / "label_proposals")
    link_or_copy(handoff / "review_metadata.jsonl", destination / "predictions.jsonl")
    link_or_copy(handoff / "truth_proposals.jsonl", destination / "truth_proposals.jsonl")
    reports = destination / "source_reports"
    for name in (
            "export_report.json", "truth_proposal_report.json",
            "flight_model_quality.json", "UPPER_HOST_RETRAIN_PROMPT.md",
            "example_truth_vs_prediction.jpg", "truth_prediction_contact_sheet.jpg"):
        source = handoff / name
        if source.exists():
            link_or_copy(source, reports / name)
    return {
        "images": len(proposal_by_image),
        "truth_proposal_frames": sum(bool(item.get("objects")) for item in proposals),
        "prediction_frames": sum(bool(item.get("detections")) for item in predictions),
        "negative_candidates": len(negative_candidates),
    }


def build_supporting_metadata(project, stage):
    metadata = stage / "metadata"
    link_tree(project / "output/datasets/flight_logs", metadata / "collection_logs/flight_logs")
    link_tree(project / "output/datasets/pipeline_logs", metadata / "collection_logs/pipeline_logs")
    calibration = metadata / "calibration"
    for source in sorted((project / "output/datasets").glob("calibration*")):
        if source.is_file():
            link_or_copy(source, calibration / source.name)


def build_manifest(stage):
    manifest_path = stage / "metadata" / "dataset_manifest.jsonl"
    sha_lines = []
    counters = Counter()
    records_by_id = {
        item["sample_id"]: item
        for item in read_jsonl(stage / "base8/metadata/frames.jsonl")
    }
    for split in ("train", "val", "test"):
        for image in sorted((stage / "base8/images" / split).glob("*.jpg")):
            record = records_by_id[image.stem]
            digest = sha256(image)
            if digest != record["image_sha256"]:
                raise RuntimeError("metadata SHA mismatch: {}".format(image))
            relative = image.relative_to(stage)
            append_jsonl(manifest_path, {
                "kind": "base8",
                "sample_id": image.stem,
                "source": record["source"],
                "split": split,
                "path": str(relative),
                "sha256": digest,
                "bytes": image.stat().st_size,
            })
            sha_lines.append("{}  {}".format(digest, relative))
            counters["base8"] += 1
            counters["base8_" + record["source"]] += 1
    official_root = stage / "review/official_flight_20260722"
    for image in sorted((official_root / "images").glob("*/*.jpg")):
        relative = image.relative_to(stage)
        digest = sha256(image)
        append_jsonl(manifest_path, {
            "kind": "official_flight_review",
            "sample_id": image.stem,
            "source": "official_flight_20260722",
            "split": "unassigned",
            "path": str(relative),
            "sha256": digest,
            "bytes": image.stat().st_size,
        })
        sha_lines.append("{}  {}".format(digest, relative))
        counters["official_flight_review"] += 1
    (stage / "metadata/SHA256SUMS.txt").write_text(
        "\n".join(sha_lines) + "\n", encoding="utf-8")
    return counters


def make_official_archive(handoff, archives):
    destination = archives / "official_flight_20260722_raw.tar.gz"
    if not destination.exists():
        temporary = destination.with_name("." + destination.name + ".tmp")
        with tarfile.open(str(temporary), "w:gz") as archive:
            archive.add(str(handoff), arcname="official_flight_20260722")
        os.replace(str(temporary), str(destination))
    with gzip.open(str(destination), "rb") as stream:
        while stream.read(1024 * 1024):
            pass
    digest = sha256(destination)
    (archives / (destination.name + ".sha256")).write_text(
        "{}  {}\n".format(digest, destination.name), encoding="utf-8")
    return digest


def prepare_archives(project, handoff):
    archives = project / "output/dataset_archives"
    archives.mkdir(parents=True, exist_ok=True)
    old = project / "output/datasets/handoff/zhihang_v1.tar.gz"
    if sha256(old) != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("existing zhihang_v1 archive SHA256 changed")
    with gzip.open(str(old), "rb") as stream:
        while stream.read(1024 * 1024):
            pass
    link_or_copy(old, archives / old.name)
    (archives / (old.name + ".sha256")).write_text(
        "{}  {}\n".format(EXPECTED_ARCHIVE_SHA256, old.name), encoding="utf-8")
    official_sha = make_official_archive(handoff, archives)
    for path in archives.iterdir():
        if path.is_file():
            path.chmod(0o444)
    return official_sha


def write_readme(stage):
    text = """# Zhihang dataset workspace

This is the only active dataset tree.

- `base8`: frozen 8-class v1 data. Never edit labels in place.
- `review`: manual review queues and append-only decisions.
- `metadata`: source manifests, checksums, collection logs and calibration evidence.

Start review:

```bash
./scripts/start_dataset_review.sh
```

Validate:

```bash
rosrun zhihang_perception_dataset validate_dataset_workspace.py --workspace output/dataset_workspace
```

Approved and corrected labels are exported to `review/exports/current`; they do not
replace `base8`.
"""
    (stage / "README.md").write_text(text, encoding="utf-8")


def set_final_dataset_path(workspace):
    path = workspace / "base8/dataset.yaml"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = "path: {}".format((workspace / "base8").resolve())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def directory_bytes(path):
    seen = set()
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        if not item.is_file():
            continue
        stat = item.stat()
        key = (stat.st_dev, stat.st_ino)
        if key not in seen:
            seen.add(key)
            total += stat.st_size
    return total


def delete_old(project):
    for relative in DELETE_RELATIVE_PATHS:
        path = project / relative
        if path.exists():
            shutil.rmtree(str(path))
    for path in (
            project / "output/datasets/flight_logs",
            project / "output/datasets/pipeline_logs"):
        if path.exists():
            shutil.rmtree(str(path))
    for path in sorted((project / "output/datasets").glob("calibration*")):
        if path.is_file():
            path.unlink()
    old_handoff = project / "output/datasets/handoff"
    if old_handoff.exists():
        shutil.rmtree(str(old_handoff))


def cleanup_existing(project, final):
    from validate_dataset_workspace import validate_workspace
    validation = validate_workspace(final)
    if not validation["passed"]:
        raise RuntimeError("refusing cleanup; workspace validation failed: {}".format(
            validation["failures"]))
    archives = project / "output/dataset_archives"
    base_archive = archives / "zhihang_v1.tar.gz"
    official_archive = archives / "official_flight_20260722_raw.tar.gz"
    if sha256(base_archive) != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError("refusing cleanup; base archive SHA256 changed")
    for archive in (base_archive, official_archive):
        with gzip.open(str(archive), "rb") as stream:
            while stream.read(1024 * 1024):
                pass
    report_path = final / "metadata/migration_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    delete_old(project)
    report["deleted_old"] = True
    report["cleanup_validation"] = validation
    report["remaining_dataset_bytes"] = (
        directory_bytes(final) +
        directory_bytes(archives) +
        directory_bytes(project / "output/datasets")
    )
    atomic_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--delete-old", action="store_true")
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    final = (args.workspace or project / "output/dataset_workspace").expanduser().resolve()
    stage = final.with_name("." + final.name + ".staging")
    old_base = project / "output/datasets/zhihang_v1"
    handoff = project / "output/upper_host_handoff/20260722T080447Z"
    if final.exists():
        if not args.delete_old:
            raise SystemExit("workspace already exists; validate it or pass --delete-old")
        report = cleanup_existing(project, final)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if stage.exists():
        raise SystemExit("staging path already exists")
    if not old_base.exists() or not handoff.exists():
        raise SystemExit("required source dataset is missing")
    before = directory_bytes(project / "output/datasets") + directory_bytes(
        project / "output/upper_host_handoff")
    stage.mkdir(parents=True)
    try:
        build_base(old_base, stage)
        legacy_count = build_legacy_queue(old_base, stage)
        official = build_official_queue(handoff, stage)
        build_supporting_metadata(project, stage)
        counters = build_manifest(stage)
        write_readme(stage)
        official_archive_sha = prepare_archives(project, handoff)
        summary = {
            "generated_at_utc": utc_now(),
            "class_names": list(MODEL_CLASSES),
            "base8": {
                "images": counters["base8"],
                "controlled": counters["base8_controlled"],
                "flight": counters["base8_flight"],
                "train": len(list((stage / "base8/images/train").glob("*.jpg"))),
                "val": len(list((stage / "base8/images/val").glob("*.jpg"))),
                "test": len(list((stage / "base8/images/test").glob("*.jpg"))),
            },
            "legacy_review_items": legacy_count,
            "official_flight": official,
        }
        atomic_json(stage / "metadata/source_summary.json", summary)

        # Import here so the migration and standalone validator share one gate.
        from validate_dataset_workspace import validate_workspace
        validation = validate_workspace(stage)
        if not validation["passed"]:
            raise RuntimeError("workspace validation failed: {}".format(validation["failures"]))
        os.replace(str(stage), str(final))
        set_final_dataset_path(final)
        report = {
            "generated_at_utc": utc_now(),
            "passed": True,
            "deleted_old": False,
            "workspace": str(final),
            "source_bytes_before": before,
            "workspace_bytes": directory_bytes(final),
            "base_archive_sha256": EXPECTED_ARCHIVE_SHA256,
            "official_archive_sha256": official_archive_sha,
            "validation": validation,
            "planned_deletions": list(DELETE_RELATIVE_PATHS),
        }
        atomic_json(final / "metadata/migration_report.json", report)
        if args.delete_old:
            delete_old(project)
            report["deleted_old"] = True
            report["remaining_dataset_bytes"] = (
                directory_bytes(final) +
                directory_bytes(project / "output/dataset_archives") +
                directory_bytes(project / "output/datasets")
            )
            atomic_json(final / "metadata/migration_report.json", report)
        print(json.dumps(report, indent=2, sort_keys=True))
    except Exception:
        if stage.exists():
            shutil.rmtree(str(stage))
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
