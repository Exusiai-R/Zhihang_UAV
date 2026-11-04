#!/usr/bin/env python3
"""Build reviewable YOLO proposals from isolated P2 truth evidence.

This development tool is intentionally outside all runtime packages. It reads
the separate truth bag only after the campaign has closed and requires the same
explicit authorization as the offline evaluator. Projected boxes are proposals
because scene occlusion cannot be proven from pose-only bags.
"""

import argparse
import bisect
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rosbag
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "offline_eval"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_perception_dataset" / "src"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_target_fusion" / "src"))

from zhihang_offline_eval.guard import validate_evidence
from zhihang_perception_dataset.geometry import CameraModel, project_aabb, quaternion_matrix
from zhihang_target_fusion.frame_transform import quaternion_from_rpy, quaternion_multiply

from debug_frame_handoff import UAV_IDS, atomic_write


TARGET_NAMES = (
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red",
)
POSE_TOPIC = "/standard_vtol_{}/mavros/local_position/pose"
CAMERA_INFO_TOPIC = "/standard_vtol_{}/camera/camera_info"
TRANSFORM_TOPIC = "/team/localization/{}/world_from_local"
TRUTH_TOPIC = "/team/offline_eval/target_truth"


def message_stamp_ns(message):
    return int(message.header.stamp.secs) * 1_000_000_000 + int(message.header.stamp.nsecs)


def bag_stamp_ns(stamp):
    return int(stamp.secs) * 1_000_000_000 + int(stamp.nsecs)


def nearest(rows, target_ns, max_gap_ns):
    stamps = [row[0] for row in rows]
    index = bisect.bisect_left(stamps, target_ns)
    candidates = rows[max(0, index - 1):min(len(rows), index + 1)]
    if not candidates:
        return None, None
    selected = min(candidates, key=lambda row: abs(row[0] - target_ns))
    gap = abs(selected[0] - target_ns)
    if gap > max_gap_ns:
        return None, gap
    return selected[1], gap


def xyz(value):
    return np.asarray((value.x, value.y, value.z), dtype=np.float64)


def xyzw(value):
    return np.asarray((value.x, value.y, value.z, value.w), dtype=np.float64)


def camera_world_pose(local_pose, transform):
    q_world_local = xyzw(transform.transform.rotation)
    r_world_local = quaternion_matrix(q_world_local)
    p_world_body = r_world_local @ xyz(local_pose.pose.position) + xyz(transform.transform.translation)
    q_world_body = quaternion_multiply(q_world_local, xyzw(local_pose.pose.orientation))
    mount_translation = np.asarray((0.0, 0.0, -0.03), dtype=np.float64)
    q_body_camera = quaternion_from_rpy(0.0, 1.5707963, 0.0)
    p_world_camera = p_world_body + quaternion_matrix(q_world_body) @ mount_translation
    q_world_camera = quaternion_multiply(q_world_body, q_body_camera)
    return p_world_camera, q_world_camera


def load_bounds(path):
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["models"]
    return {name: (row["min"], row["max"]) for name, row in raw.items()}


def validate_review_row(row, output_root):
    uav = row.get("uav_id")
    if uav not in UAV_IDS:
        raise ValueError("review row contains an invalid uav_id")
    relative = Path(str(row.get("image", "")))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("review row contains an unsafe image path")
    expected_prefix = ("images", uav)
    if relative.parts[:2] != expected_prefix:
        raise ValueError("review row image path disagrees with uav_id")
    image = (output_root / relative).resolve()
    try:
        image.relative_to(output_root)
    except ValueError as exc:
        raise ValueError("review image escapes the handoff directory") from exc
    if not image.is_file() or image.is_symlink():
        raise ValueError("review image is missing or is a symlink")
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    if digest != row.get("image_sha256"):
        raise ValueError("review image SHA256 mismatch")
    return image


def read_inputs(team_bag, truth_bag):
    pose_topics = {POSE_TOPIC.format(index): "uav{}".format(index) for index in range(3)}
    info_topics = {CAMERA_INFO_TOPIC.format(index): "uav{}".format(index) for index in range(3)}
    transform_topics = {TRANSFORM_TOPIC.format(uav): uav for uav in UAV_IDS}
    poses = {uav: [] for uav in UAV_IDS}
    infos = {}
    transforms = {}
    with rosbag.Bag(str(team_bag), "r") as bag:
        topics = list(pose_topics) + list(info_topics) + list(transform_topics)
        for topic, message, _ in bag.read_messages(topics=topics):
            if topic in pose_topics:
                poses[pose_topics[topic]].append((message_stamp_ns(message), message))
            elif topic in info_topics:
                infos.setdefault(info_topics[topic], message)
            else:
                transforms.setdefault(transform_topics[topic], message)
    truths = []
    with rosbag.Bag(str(truth_bag), "r") as bag:
        for _, message, stamp in bag.read_messages(topics=[TRUTH_TOPIC]):
            truths.append((bag_stamp_ns(stamp), dict(zip(message.name, message.pose))))
    return poses, infos, transforms, truths


def build(args):
    team_bag = args.team_bag.resolve()
    truth_bag = args.truth_bag.resolve()
    manifest = args.manifest.resolve()
    _, evidence_hashes = validate_evidence(team_bag, truth_bag, manifest, args.authorization)
    output = args.output.resolve()
    review_metadata = args.review_metadata.resolve()
    if review_metadata.parent != output:
        raise ValueError("review metadata and proposal output must share one handoff directory")
    export_report_path = output / "export_report.json"
    export_report = json.loads(export_report_path.read_text(encoding="utf-8"))
    if export_report.get("source_team_bag_sha256") != evidence_hashes["team_bag"]:
        raise ValueError("frame export does not belong to the validated team bag")
    rows = [json.loads(line) for line in args.review_metadata.read_text(encoding="utf-8").splitlines() if line]
    for row in rows:
        validate_review_row(row, output)
    bounds = load_bounds(args.bounds)
    poses, infos, transforms, truths = read_inputs(team_bag, truth_bag)
    max_gap_ns = int(args.max_gap_ms * 1_000_000)
    output_rows = []
    rejected = 0
    for row in rows:
        uav = row["uav_id"]
        stamp_ns = int(row["stamp_ns"])
        pose, pose_gap = nearest(poses.get(uav, []), stamp_ns, max_gap_ns)
        truth, truth_gap = nearest(truths, stamp_ns, max_gap_ns)
        if pose is None or truth is None or uav not in infos or uav not in transforms:
            rejected += 1
            continue
        info = infos[uav]
        camera = CameraModel(int(info.width), int(info.height), float(info.K[0]),
                             float(info.K[4]), float(info.K[2]), float(info.K[5]))
        camera_position, camera_quaternion = camera_world_pose(pose, transforms[uav])
        objects = []
        label_lines = []
        for class_id, name in enumerate(TARGET_NAMES):
            target = truth.get(name)
            if target is None or name not in bounds:
                continue
            box = project_aabb(camera, camera_position, camera_quaternion,
                               xyz(target.position), xyzw(target.orientation),
                               bounds[name][0], bounds[name][1])
            if box is None:
                continue
            yolo = box.yolo(camera.width, camera.height)
            label_lines.append("{} {:.8f} {:.8f} {:.8f} {:.8f}".format(class_id, *yolo))
            objects.append({"class_id": class_id, "class_name": name,
                            "xyxy": [box.xmin, box.ymin, box.xmax, box.ymax],
                            "yolo": list(yolo)})
        image = Path(row["image"])
        label = Path("label_proposals") / image.parent.name / (image.stem + ".txt")
        atomic_write(output / label, (("\n".join(label_lines) + "\n") if label_lines else "").encode())
        output_rows.append({
            "image": row["image"], "label_proposal": label.as_posix(),
            "stamp_ns": stamp_ns, "uav_id": uav, "objects": objects,
            "pose_gap_ms": pose_gap / 1e6, "truth_gap_ms": truth_gap / 1e6,
            "offline_truth_authorized": True, "manual_review_required": True,
            "occlusion_not_resolved": True,
        })
    payload = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in output_rows)
    atomic_write(output / "truth_proposals.jsonl", payload)
    report = {
        "schema_version": 1, "input_frames": len(rows),
        "proposal_frames": len(output_rows), "sync_rejected_frames": rejected,
        "frames_with_projected_targets": sum(bool(row["objects"]) for row in output_rows),
        "empty_truth_proposals": sum(not row["objects"] for row in output_rows),
        "manual_review_required": True,
        "warning": "Pose-derived boxes do not resolve occlusion; review before training.",
    }
    atomic_write(output / "truth_proposal_report.json",
                 (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("team_bag", type=Path)
    parser.add_argument("truth_bag", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("review_metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bounds", type=Path, default=ROOT / "src/zhihang_perception_dataset/config/model_bounds.yaml")
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    args = parser.parse_args()
    if args.max_gap_ms <= 0 or args.max_gap_ms > 250:
        parser.error("--max-gap-ms must be in (0, 250]")
    print(json.dumps(build(args), indent=2))


if __name__ == "__main__":
    main()
