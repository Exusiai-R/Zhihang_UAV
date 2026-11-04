#!/usr/bin/env python3
"""Select review frames from closed bags using offline target projection.

This development-only tool keeps truth outside the competition runtime.  It
reads a closed team bag and its separately recorded truth bag, projects all
eight targets, and writes an image only when the requested target satisfies the
configured visibility geometry.  Projection does not resolve occlusion, so all
outputs remain proposals requiring review.
"""

import argparse
import bisect
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rosbag


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools" / "offline_eval"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_perception_dataset" / "src"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_target_fusion" / "src"))

from zhihang_offline_eval.guard import validate_evidence
from zhihang_perception_dataset.geometry import CameraModel, project_aabb

from build_offline_truth_proposals import (
    TARGET_NAMES,
    camera_world_pose,
    load_bounds,
    read_inputs,
    xyz,
    xyzw,
)
from debug_frame_handoff import (
    DATASET_TOPIC_TEMPLATE,
    DEBUG_TOPIC_TEMPLATE,
    DETECTION_TOPIC_TEMPLATE,
    UAV_IDS,
    atomic_write,
    detection_record,
    file_sha256,
    stamp_ns,
)


AUTHORIZATION = "EVALUATE_BAG_ONLY"


class NearestIndex:
    """Immutable timestamp index with O(log n) nearest-neighbour lookup."""

    def __init__(self, rows):
        self.rows = tuple(rows)
        self.stamps = tuple(int(row[0]) for row in self.rows)

    def nearest(self, target_ns, max_gap_ns):
        index = bisect.bisect_left(self.stamps, int(target_ns))
        candidates = self.rows[max(0, index - 1):min(len(self.rows), index + 1)]
        if not candidates:
            return None, None
        selected = min(candidates, key=lambda row: abs(int(row[0]) - int(target_ns)))
        gap = abs(int(selected[0]) - int(target_ns))
        if gap > int(max_gap_ns):
            return None, gap
        return selected[1], gap


def short_side(box):
    return min(float(box.xmax - box.xmin), float(box.ymax - box.ymin))


def distance_metres(camera_position, target_pose):
    return float(np.linalg.norm(camera_position - xyz(target_pose.position)))


def target_candidate(objects, target_name, minimum_px, maximum_distance_m):
    candidates = [row for row in objects if row["class_name"] == target_name]
    if not candidates:
        return None, "not_projected"
    selected = candidates[0]
    if bool(selected.get("edge_clipped", False)):
        return None, "edge_clipped"
    if float(selected["short_side_px"]) < float(minimum_px):
        return None, "below_minimum_px"
    if maximum_distance_m is not None and float(selected["distance_m"]) > float(maximum_distance_m):
        return None, "beyond_maximum_distance"
    return selected, "selected"


def rate_allowed(last_stamp_ns, stamp_value_ns, maximum_hz):
    if maximum_hz is None or maximum_hz <= 0.0 or last_stamp_ns is None:
        return True
    return int(stamp_value_ns) - int(last_stamp_ns) >= int(round(1e9 / maximum_hz))


def encode_jsonl(rows):
    return b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )


def build(args):
    team_bag = args.team_bag.resolve()
    truth_bag = args.truth_bag.resolve()
    manifest = args.manifest.resolve()
    output = args.output.resolve()
    if args.authorization != AUTHORIZATION:
        raise ValueError("offline truth authorization token is invalid")
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory already exists and is not empty")
    output.mkdir(parents=True, exist_ok=True)

    _, evidence_hashes = validate_evidence(
        team_bag, truth_bag, manifest, args.authorization
    )
    target_name = str(args.target)
    if target_name not in TARGET_NAMES:
        raise ValueError("target must be one of: {}".format(", ".join(TARGET_NAMES)))

    bounds = load_bounds(args.bounds)
    poses, infos, transforms, truths = read_inputs(team_bag, truth_bag)
    if not truths:
        raise ValueError("truth bag contains no target truth")
    max_gap_ns = int(float(args.max_gap_ms) * 1_000_000)
    pose_indices = {uav: NearestIndex(poses.get(uav, [])) for uav in UAV_IDS}
    truth_index = NearestIndex(truths)

    detection_topics = {DETECTION_TOPIC_TEMPLATE.format(uav): uav for uav in UAV_IDS}
    template = (
        DATASET_TOPIC_TEMPLATE
        if args.image_source == "dataset"
        else DEBUG_TOPIC_TEMPLATE
    )
    image_topics = {template.format(uav): uav for uav in UAV_IDS}
    detections = {}
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(detection_topics)):
            uav = detection_topics[topic]
            record = detection_record(message)
            if record["uav_id"] != uav:
                raise RuntimeError("detection topic/uav_id mismatch")
            detections[(uav, int(record["stamp_ns"]))] = record

    rows = []
    proposals = []
    last_saved = {uav: None for uav in UAV_IDS}
    reason_counts = {
        "selected": 0,
        "not_projected": 0,
        "below_minimum_px": 0,
        "beyond_maximum_distance": 0,
        "edge_clipped": 0,
        "rate_limited": 0,
        "sync_rejected": 0,
        "unmatched_detection": 0,
    }
    selected_by_uav = {uav: 0 for uav in UAV_IDS}
    selected_distances = []
    selected_short_sides = []

    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(image_topics)):
            uav = image_topics[topic]
            image_stamp_ns = stamp_ns(message)
            pose, pose_gap = pose_indices[uav].nearest(image_stamp_ns, max_gap_ns)
            truth, truth_gap = truth_index.nearest(image_stamp_ns, max_gap_ns)
            if pose is None or truth is None or uav not in infos or uav not in transforms:
                reason_counts["sync_rejected"] += 1
                continue
            info = infos[uav]
            camera = CameraModel(
                int(info.width), int(info.height), float(info.K[0]),
                float(info.K[4]), float(info.K[2]), float(info.K[5])
            )
            camera_position, camera_quaternion = camera_world_pose(pose, transforms[uav])
            objects = []
            for class_id, name in enumerate(TARGET_NAMES):
                target_pose = truth.get(name)
                if target_pose is None or name not in bounds:
                    continue
                box = project_aabb(
                    camera, camera_position, camera_quaternion,
                    xyz(target_pose.position), xyzw(target_pose.orientation),
                    bounds[name][0], bounds[name][1]
                )
                if box is None:
                    continue
                yolo = box.yolo(camera.width, camera.height)
                objects.append({
                    "class_id": class_id,
                    "class_name": name,
                    "distance_m": distance_metres(camera_position, target_pose),
                    "edge_clipped": bool(
                        box.xmin <= args.edge_margin_px
                        or box.ymin <= args.edge_margin_px
                        or box.xmax >= camera.width - args.edge_margin_px
                        or box.ymax >= camera.height - args.edge_margin_px
                    ),
                    "short_side_px": short_side(box),
                    "xyxy": [box.xmin, box.ymin, box.xmax, box.ymax],
                    "yolo": list(yolo),
                })

            selected, reason = target_candidate(
                objects, target_name, args.minimum_px, args.maximum_distance_m
            )
            if selected is None:
                reason_counts[reason] += 1
                continue
            if not rate_allowed(last_saved[uav], image_stamp_ns, args.maximum_hz):
                reason_counts["rate_limited"] += 1
                continue

            record = detections.get((uav, image_stamp_ns))
            if record is None:
                reason_counts["unmatched_detection"] += 1
                record = {
                    "stamp_ns": image_stamp_ns,
                    "uav_id": uav,
                    "image_width": camera.width,
                    "image_height": camera.height,
                    "model_name": "",
                    "model_sha256": "",
                    "frame_age_ms": None,
                    "inference_ms": None,
                    "detections": [],
                    "review_required": True,
                    "training_label": False,
                }
            payload = bytes(message.data)
            name = "{}_{}.jpg".format(uav, image_stamp_ns)
            relative_image = Path("images") / uav / name
            relative_label = Path("label_proposals") / uav / (Path(name).stem + ".txt")
            atomic_write(output / relative_image, payload)
            label_payload = "".join(
                "{} {:.8f} {:.8f} {:.8f} {:.8f}\n".format(
                    row["class_id"], *row["yolo"]
                )
                for row in objects
            ).encode("utf-8")
            atomic_write(output / relative_label, label_payload)

            review_row = dict(record)
            review_row.update({
                "image": relative_image.as_posix(),
                "image_height": camera.height,
                "image_sha256": hashlib.sha256(payload).hexdigest(),
                "image_width": camera.width,
                "offline_selection": {
                    "authorization": AUTHORIZATION,
                    "maximum_distance_m": args.maximum_distance_m,
                    "minimum_short_side_px": args.minimum_px,
                    "target": target_name,
                },
            })
            rows.append(review_row)
            proposals.append({
                "image": relative_image.as_posix(),
                "label_proposal": relative_label.as_posix(),
                "manual_review_required": True,
                "objects": objects,
                "occlusion_not_resolved": True,
                "offline_truth_authorized": True,
                "pose_gap_ms": pose_gap / 1e6,
                "selected_target": selected,
                "stamp_ns": image_stamp_ns,
                "truth_gap_ms": truth_gap / 1e6,
                "uav_id": uav,
            })
            last_saved[uav] = image_stamp_ns
            reason_counts["selected"] += 1
            selected_by_uav[uav] += 1
            selected_distances.append(float(selected["distance_m"]))
            selected_short_sides.append(float(selected["short_side_px"]))

    rows.sort(key=lambda row: (int(row["stamp_ns"]), str(row["uav_id"])))
    proposals.sort(key=lambda row: (int(row["stamp_ns"]), str(row["uav_id"])))
    atomic_write(output / "review_metadata.jsonl", encode_jsonl(rows))
    atomic_write(output / "truth_proposals.jsonl", encode_jsonl(proposals))
    report = {
        "schema_version": 1,
        "authorization": AUTHORIZATION,
        "source_team_bag": str(team_bag),
        "source_team_bag_sha256": evidence_hashes["team_bag"],
        "source_truth_bag": str(truth_bag),
        "source_truth_bag_sha256": evidence_hashes["truth_bag"],
        "target": target_name,
        "minimum_short_side_px": float(args.minimum_px),
        "maximum_distance_m": args.maximum_distance_m,
        "maximum_hz_per_uav": args.maximum_hz,
        "edge_margin_px": float(args.edge_margin_px),
        "selected_frames": len(rows),
        "selected_by_uav": selected_by_uav,
        "reason_counts": reason_counts,
        "selected_distance_m": _summary(selected_distances),
        "selected_short_side_px": _summary(selected_short_sides),
        "complete_eight_class_proposals": True,
        "manual_review_required": True,
        "warning": "Truth projection does not resolve occlusion or guarantee visibility.",
    }
    atomic_write(
        output / "target_export_report.json",
        (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    checksum_lines = []
    for relative in ("review_metadata.jsonl", "truth_proposals.jsonl", "target_export_report.json"):
        checksum_lines.append("{}  {}\n".format(file_sha256(output / relative), relative))
    atomic_write(output / "SHA256SUMS.txt", "".join(checksum_lines).encode("utf-8"))
    return report


def _summary(values):
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    ordered = sorted(float(value) for value in values)
    middle = len(ordered) // 2
    median = (
        ordered[middle]
        if len(ordered) % 2
        else 0.5 * (ordered[middle - 1] + ordered[middle])
    )
    return {
        "count": len(ordered),
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("team_bag", type=Path)
    parser.add_argument("truth_bag", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", required=True, choices=TARGET_NAMES)
    parser.add_argument(
        "--image-source", choices=("dataset", "debug"), default="dataset",
        help="dataset keeps all rate-bounded camera frames; debug keeps detector-matched frames",
    )
    parser.add_argument("--minimum-px", type=float, default=12.0)
    parser.add_argument("--maximum-distance-m", type=float, default=150.0)
    parser.add_argument("--maximum-hz", type=float, default=5.0)
    parser.add_argument("--edge-margin-px", type=float, default=2.0)
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    parser.add_argument(
        "--bounds", type=Path,
        default=ROOT / "src/zhihang_perception_dataset/config/model_bounds.yaml",
    )
    parser.add_argument("--authorization", required=True)
    args = parser.parse_args()
    if args.minimum_px <= 0.0:
        parser.error("--minimum-px must be positive")
    if args.maximum_distance_m <= 0.0:
        parser.error("--maximum-distance-m must be positive")
    if args.maximum_hz <= 0.0 or args.maximum_hz > 30.0:
        parser.error("--maximum-hz must be in (0, 30]")
    if args.edge_margin_px < 0.0:
        parser.error("--edge-margin-px must be non-negative")
    if args.max_gap_ms <= 0.0 or args.max_gap_ms > 250.0:
        parser.error("--max-gap-ms must be in (0, 250]")
    print(json.dumps(build(args), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
