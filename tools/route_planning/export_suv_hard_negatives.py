#!/usr/bin/env python3
"""Export misdetected-tree crops as hard negatives for detector retraining.

The realview-v2 detector reports olive-green trees/bushes as suv_camo
(20260812T184709Z smoke: 141 false-positive frames, dominant hue ~30-45 deg,
flat or tall boxes).  This tool crops every suv_camo detection whose world
localization is farther than 50 m from the recorded truth and writes the
image patch plus metadata for a future training handoff.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import rosbag


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "p2_campaign"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "offline_eval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "zhihang_target_fusion" / "src"))

from audit_dynamic_detection_visibility import NearestIndex, world_body_pose  # noqa: E402
from build_offline_truth_proposals import read_inputs  # noqa: E402
from zhihang_target_fusion.geometry import CameraIntrinsics, CameraMount, pixel_to_ground  # noqa: E402


IMAGE_TOPICS = {
    "/team/qualification/uav{}/inference_image/compressed".format(index): "uav{}".format(index)
    for index in range(3)
}
DETECTION_TOPICS = {
    "/team/perception/uav{}/detections".format(index): "uav{}".format(index)
    for index in range(3)
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--distance-threshold-m", type=float, default=50.0,
        help="world localization error above which a detection is a false positive",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit("output directory already exists; refusing to overwrite")
    crops = args.output_dir / "crops"
    crops.mkdir(parents=True)

    poses, infos, transforms, truths = read_inputs(str(args.team_bag), str(args.truth_bag))
    pose_indices = {uav: NearestIndex(rows) for uav, rows in poses.items()}
    suv_truth = [
        (stamp_ns * 1e-9, row["suv_camo"].position.x, row["suv_camo"].position.y)
        for stamp_ns, row in truths
        if "suv_camo" in row
    ]

    def nearest_truth(stamp_ns):
        stamp = stamp_ns * 1e-9
        best = min(suv_truth, key=lambda item: abs(item[0] - stamp))
        return best if abs(best[0] - stamp) < 0.25 else None

    images = {}
    with rosbag.Bag(str(args.team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(IMAGE_TOPICS)):
            uav = IMAGE_TOPICS[topic]
            stamp = int(message.header.stamp.secs) * 1_000_000_000 + message.header.stamp.nsecs
            images[(uav, stamp)] = bytes(message.data)

    rows = []
    with rosbag.Bag(str(args.team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(DETECTION_TOPICS)):
            uav = DETECTION_TOPICS[topic]
            stamp = int(message.header.stamp.secs) * 1_000_000_000 + message.header.stamp.nsecs
            jpeg = images.get((uav, stamp))
            pose, _ = pose_indices[uav].nearest(stamp, 100_000_000)
            if jpeg is None or pose is None or uav not in infos or uav not in transforms:
                continue
            truth = nearest_truth(stamp)
            info = infos[uav]
            intrinsics = CameraIntrinsics(
                info.K[0], info.K[4], info.K[2], info.K[5], info.width, info.height)
            world_pose = world_body_pose(stamp, pose, transforms[uav])
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            for detection in message.detections:
                if str(detection.class_name) != "suv_camo":
                    continue
                box = (int(detection.x1), int(detection.y1), int(detection.x2), int(detection.y2))
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                is_false = True
                if truth is not None:
                    try:
                        result = pixel_to_ground(
                            ((detection.x1 + detection.x2) * 0.5,
                             (detection.y1 + detection.y2) * 0.5),
                            intrinsics, world_pose, CameraMount(),
                            target_center_height_m=1.078269,
                            maximum_ground_range_m=120.0,
                        )
                        error = float(np.hypot(
                            result.position_enu[0] - truth[1],
                            result.position_enu[1] - truth[2],
                        ))
                        is_false = error > args.distance_threshold_m
                    except ValueError:
                        pass
                if not is_false:
                    continue
                patch = image[box[1]:box[3], box[0]:box[2]]
                name = "{}_{}_{}_{}.jpg".format(uav, stamp, box[0], box[1])
                crop_path = crops / name
                cv2.imwrite(str(crop_path), patch)
                rows.append({
                    "image": str(crop_path.relative_to(args.output_dir)),
                    "uav": uav,
                    "stamp_ns": stamp,
                    "box_xyxy": box,
                    "confidence": float(detection.confidence),
                    "label": "background_hard_negative",
                })

    (args.output_dir / "hard_negatives.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "false_positive_crops": len(rows),
        "distance_threshold_m": args.distance_threshold_m,
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
