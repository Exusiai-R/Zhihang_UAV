#!/usr/bin/env python3
"""Build an immutable model8 training handoff with real-view supplements."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import yaml

from zhihang_perception_dataset import MODEL_CLASSES


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def validate_label(path: Path) -> None:
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise RuntimeError("{}:{} invalid YOLO field count".format(path, line_no))
        category = int(fields[0])
        values = [float(value) for value in fields[1:]]
        if category not in range(len(MODEL_CLASSES)) or any(v < 0.0 or v > 1.0 for v in values):
            raise RuntimeError("{}:{} invalid YOLO value".format(path, line_no))
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise RuntimeError("{}:{} non-positive box".format(path, line_no))


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def add_sample(image: Path, label: Path, split: str, source: str, run_id: str,
               output: Path, manifest, hashes, class_counts) -> None:
    if image.stem != label.stem:
        raise RuntimeError("image/label name mismatch: {} {}".format(image, label))
    target_image = output / "images" / split / image.name
    target_label = output / "labels" / split / label.name
    if target_image.exists() or target_label.exists():
        raise RuntimeError("duplicate output sample name: {}".format(image.name))
    validate_label(label)
    digest = sha256(image)
    previous = hashes.get(digest)
    if previous and previous != split:
        raise RuntimeError("cross-split image duplicate: {} in {} and {}".format(image.name, previous, split))
    hashes[digest] = split
    link_or_copy(image, target_image)
    link_or_copy(label, target_label)
    classes = []
    for line in label.read_text().splitlines():
        if line.strip():
            name = MODEL_CLASSES[int(line.split()[0])]
            classes.append(name)
            class_counts[name] += 1
    manifest.append({"sample_id": image.stem, "split": split, "source": source,
                     "run_id": run_id, "image_sha256": digest, "classes": classes})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--specialized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--handoff-doc", type=Path, required=True)
    parser.add_argument("--zip", dest="zip_path", type=Path, required=True)
    args = parser.parse_args()
    base, specialized, output = args.base.resolve(), args.specialized.resolve(), args.output.resolve()
    if output.exists():
        raise RuntimeError("refusing to overwrite existing output: {}".format(output))
    if not (base / "images").is_dir() or not (base / "labels").is_dir():
        raise RuntimeError("base dataset layout is incomplete")
    runs = sorted(specialized.glob("suv_red_real_*"))
    if len(runs) != 5:
        raise RuntimeError("exactly five completed real-view runs are required")
    for run in runs:
        if not (run / "specialized_manifest.json").is_file():
            raise RuntimeError("incomplete specialized run: {}".format(run.name))
    output.mkdir(parents=True)
    manifest, hashes, classes = [], {}, Counter()
    # Preserve all base splits exactly. New real-view frames are grouped by
    # entire run: first four train, final run validation. Test stays frozen.
    for split in ("train", "val", "test"):
        for image in sorted((base / "images" / split).glob("*.jpg")):
            add_sample(image, base / "labels" / split / (image.stem + ".txt"), split,
                       "base8", "base8", output, manifest, hashes, classes)
    for index, run in enumerate(runs):
        split = "train" if index < 4 else "val"
        for image in sorted((run / "raw/images").glob("*.jpg")):
            add_sample(image, run / "raw/labels_model8" / (image.stem + ".txt"), split,
                       "real_view_team_clone", run.name, output, manifest, hashes, classes)
    expected = {"train": 10400, "val": 1400, "test": 1200}
    actual = {split: len(list((output / "images" / split).glob("*.jpg")))
              for split in expected}
    if actual != expected:
        raise RuntimeError("unexpected split totals: {}".format(actual))
    yaml.safe_dump({"path": str(output), "train": "images/train", "val": "images/val",
                    "test": "images/test", "names": {i: name for i, name in enumerate(MODEL_CLASSES)}},
                   (output / "dataset.yaml").open("w"), sort_keys=False)
    metadata = output / "metadata"
    metadata.mkdir(exist_ok=True)
    with (metadata / "dataset_manifest.jsonl").open("w", encoding="utf-8") as stream:
        for row in manifest:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {"dataset": "zhihang_model8_v2_realview", "frames": sum(actual.values()),
              "splits": actual, "instances": dict(classes), "base_frames": 12000,
              "real_view_frames": 1000, "real_view_train_runs": [run.name for run in runs[:4]],
              "real_view_val_run": runs[4].name, "frozen_test_frames": 1200,
              "integrity": {"cross_split_sha256_duplicates": 0, "yolo_validation": "passed"}}
    atomic_json(metadata / "merge_report.json", report)
    shutil.copy2(args.handoff_doc, output / "UPPER_HOST_REALVIEW_V2_HANDOFF.md")
    sha_lines = []
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        sha_lines.append("{}  {}".format(sha256(path), path.relative_to(output)))
    (output / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(p for p in output.rglob("*") if p.is_file()):
            archive.write(path, Path("zhihang_model8_v2_realview") / path.relative_to(output))
        package = Path(__file__).resolve().parents[1]
        for extra in (package / "requirements-train.txt", package / "config/train_yolo26s.yaml",
                      package / "config/train_yolo26n.yaml"):
            archive.write(extra, Path("zhihang_model8_v2_realview/training") / extra.name)
    atomic_json(args.zip_path.with_suffix(args.zip_path.suffix + ".json"), {
        "archive": args.zip_path.name, "bytes": args.zip_path.stat().st_size,
        "sha256": sha256(args.zip_path), "dataset": report["dataset"], "frames": report["frames"]})
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
