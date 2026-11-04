#!/usr/bin/env python3
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    validation = json.loads((root / "reports/validation.json").read_text())
    if validation.get("errors") or validation.get("frames") != 12000:
        raise SystemExit("refusing handoff: validated 12,000-frame dataset required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
        for relative in ("images", "labels_model8", "labels_coarse2", "annotations",
                         "metadata", "previews", "reports", "crops", "dataset.yaml"):
            path = root / relative
            if path.exists():
                archive.add(path, arcname=f"zhihang_v1/{relative}", recursive=True)
        package_root = Path(__file__).resolve().parents[1]
        for source in (package_root / "requirements-train.txt",
                       package_root / "config/train_yolo26s.yaml",
                       package_root / "config/train_yolo26n.yaml"):
            archive.add(source, arcname=f"zhihang_v1/training/{source.name}")
    temporary.replace(args.output)
    digest = sha256(args.output)
    manifest = {"archive": args.output.name, "bytes": args.output.stat().st_size,
                "sha256": digest, "frames": validation["frames"]}
    args.output.with_suffix(args.output.suffix + ".sha256").write_text(
        f"{digest}  {args.output.name}\n")
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
