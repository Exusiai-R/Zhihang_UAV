#!/usr/bin/env python3
"""Measure whether dynamic truth was visible and detected in a closed run."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sys

import numpy as np
import rosbag


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "p2_campaign"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_perception_dataset" / "src"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_target_fusion" / "src"))

from build_offline_truth_proposals import (
    camera_world_pose,
    load_bounds,
    quaternion_matrix,
    quaternion_multiply,
    read_inputs,
    xyz,
    xyzw,
)
from debug_frame_handoff import atomic_write
from zhihang_perception_dataset.geometry import CameraModel, project_aabb
from zhihang_target_fusion.geometry import (
    CameraIntrinsics,
    CameraMount,
    pixel_to_ground,
)
from zhihang_target_fusion.pose_buffer import TimedPose


AUTHORIZATION = "EVALUATE_BAG_ONLY"
CLASSES = ("suv_camo", "person_red")
TARGET_CENTER_HEIGHT_M = {"suv_camo": 1.078269, "person_red": 0.965021}
MAXIMUM_GROUND_RANGE_M = {"suv_camo": 120.0, "person_red": 90.0}
DETECTION_TOPICS = {
    "/team/perception/uav{}/detections".format(index): "uav{}".format(index)
    for index in range(3)
}


class NearestIndex:
    def __init__(self, rows):
        self.rows = tuple(rows)
        self.stamps = tuple(int(row[0]) for row in self.rows)

    def nearest(self, target_ns, max_gap_ns):
        position = bisect_left(self.stamps, int(target_ns))
        candidates = self.rows[max(0, position - 1):min(len(self.rows), position + 1)]
        if not candidates:
            return None, None
        selected = min(candidates, key=lambda row: (abs(row[0] - target_ns), row[0]))
        gap = abs(int(selected[0]) - int(target_ns))
        if gap > int(max_gap_ns):
            return None, gap
        return selected[1], gap


def box_iou(first, second):
    ax1, ay1, ax2, ay2 = map(float, first)
    bx1, by1, bx2, by2 = map(float, second)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    first_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    second_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered))) - 1))
    return ordered[index]


def _new_counter():
    return {
        "projected_frames": 0,
        "usable_6px_frames": 0,
        "usable_12px_frames": 0,
        "edge_clipped_frames": 0,
        "same_class_detection_frames": 0,
        "iou_0_10_frames": 0,
        "iou_0_30_frames": 0,
        "iou_0_50_frames": 0,
        "short_sides_px": [],
        "distances_m": [],
        "best_ious": [],
        "best_confidences": [],
        "matched_localization_errors_m": [],
        "matched_ground_ranges_m": [],
        "matched_projection_rejections": 0,
    }


def _summarize(counter):
    projected = int(counter["projected_frames"])
    result = {
        key: int(value)
        for key, value in counter.items()
        if not isinstance(value, list)
    }
    result.update({
        "recall_iou_0_30": (
            float(counter["iou_0_30_frames"]) / projected if projected else 0.0
        ),
        "short_side_px": {
            "min": min(counter["short_sides_px"]) if counter["short_sides_px"] else None,
            "median": percentile(counter["short_sides_px"], 0.5),
            "p90": percentile(counter["short_sides_px"], 0.9),
            "max": max(counter["short_sides_px"]) if counter["short_sides_px"] else None,
        },
        "distance_m": {
            "min": min(counter["distances_m"]) if counter["distances_m"] else None,
            "median": percentile(counter["distances_m"], 0.5),
            "max": max(counter["distances_m"]) if counter["distances_m"] else None,
        },
        "best_iou": {
            "median": percentile(counter["best_ious"], 0.5),
            "max": max(counter["best_ious"]) if counter["best_ious"] else None,
        },
        "matched_confidence": {
            "median": percentile(counter["best_confidences"], 0.5),
            "min": min(counter["best_confidences"]) if counter["best_confidences"] else None,
            "max": max(counter["best_confidences"]) if counter["best_confidences"] else None,
        },
        "matched_localization_error_m": {
            "min": min(counter["matched_localization_errors_m"])
            if counter["matched_localization_errors_m"] else None,
            "median": percentile(counter["matched_localization_errors_m"], 0.5),
            "max": max(counter["matched_localization_errors_m"])
            if counter["matched_localization_errors_m"] else None,
        },
        "matched_ground_range_m": {
            "min": min(counter["matched_ground_ranges_m"])
            if counter["matched_ground_ranges_m"] else None,
            "median": percentile(counter["matched_ground_ranges_m"], 0.5),
            "max": max(counter["matched_ground_ranges_m"])
            if counter["matched_ground_ranges_m"] else None,
        },
    })
    return result


def world_body_pose(stamp_ns, local_pose, transform):
    rotation = quaternion_matrix(xyzw(transform.transform.rotation))
    position = rotation @ xyz(local_pose.pose.position) + xyz(
        transform.transform.translation)
    quaternion = quaternion_multiply(
        xyzw(transform.transform.rotation), xyzw(local_pose.pose.orientation))
    return TimedPose.create(
        int(stamp_ns), tuple(position), tuple(quaternion))


def audit(team_bag, truth_bag, bounds_path, max_gap_ns=100_000_000):
    bounds = load_bounds(bounds_path)
    poses, infos, transforms, truths = read_inputs(team_bag, truth_bag)
    pose_indices = {uav: NearestIndex(rows) for uav, rows in poses.items()}
    truth_index = NearestIndex(truths)
    counters = {
        class_name: {
            "all": _new_counter(),
            "uav0": _new_counter(),
            "uav1": _new_counter(),
            "uav2": _new_counter(),
        }
        for class_name in CLASSES
    }
    sync_rejected = 0
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _bag_time in bag.read_messages(topics=list(DETECTION_TOPICS)):
            uav = DETECTION_TOPICS[topic]
            stamp = int(message.header.stamp.secs) * 1_000_000_000 + int(message.header.stamp.nsecs)
            pose, _ = pose_indices[uav].nearest(stamp, max_gap_ns)
            truth, _ = truth_index.nearest(stamp, max_gap_ns)
            if pose is None or truth is None or uav not in infos or uav not in transforms:
                sync_rejected += 1
                continue
            info = infos[uav]
            camera = CameraModel(
                int(info.width), int(info.height), float(info.K[0]),
                float(info.K[4]), float(info.K[2]), float(info.K[5]),
            )
            camera_position, camera_quaternion = camera_world_pose(pose, transforms[uav])
            for class_name in CLASSES:
                target = truth.get(class_name)
                if target is None:
                    continue
                box = project_aabb(
                    camera, camera_position, camera_quaternion,
                    xyz(target.position), xyzw(target.orientation),
                    bounds[class_name][0], bounds[class_name][1],
                )
                if box is None:
                    continue
                truth_box = (box.xmin, box.ymin, box.xmax, box.ymax)
                short_side = min(box.xmax - box.xmin, box.ymax - box.ymin)
                distance = float(np.linalg.norm(camera_position - xyz(target.position)))
                edge = bool(
                    box.xmin <= 2.0 or box.ymin <= 2.0
                    or box.xmax >= camera.width - 2.0
                    or box.ymax >= camera.height - 2.0
                )
                detections = [
                    row for row in message.detections
                    if str(row.class_name) == class_name
                ]
                scored = [
                    (box_iou(truth_box, (row.x1, row.y1, row.x2, row.y2)), row)
                    for row in detections
                ]
                best_iou, best_detection = max(
                    scored, key=lambda item: item[0], default=(0.0, None))
                best_confidence = (
                    None if best_detection is None
                    else float(best_detection.confidence))
                localization_error = None
                localization_ground_range = None
                localization_rejected = False
                # Include partially clipped boxes down to IoU 0.10.  The
                # report keeps the stricter 0.30/0.50 counts separately, while
                # this localization check answers whether every plausible
                # near-edge detection would still produce a usable map point.
                if best_detection is not None and best_iou >= 0.10:
                    try:
                        intrinsics = CameraIntrinsics(
                            float(info.K[0]), float(info.K[4]),
                            float(info.K[2]), float(info.K[5]),
                            int(info.width), int(info.height),
                        )
                        world_pose = world_body_pose(stamp, pose, transforms[uav])
                        result = pixel_to_ground(
                            ((float(best_detection.x1) + float(best_detection.x2)) * 0.5,
                             (float(best_detection.y1) + float(best_detection.y2)) * 0.5),
                            intrinsics,
                            world_pose,
                            CameraMount(),
                            target_center_height_m=TARGET_CENTER_HEIGHT_M[class_name],
                            maximum_ground_range_m=MAXIMUM_GROUND_RANGE_M[class_name],
                        )
                        truth_xy = xyz(target.position)[:2]
                        estimated_xy = np.asarray(result.position_enu[:2])
                        localization_error = float(np.linalg.norm(
                            estimated_xy - truth_xy))
                        localization_ground_range = float(np.linalg.norm(
                            estimated_xy - np.asarray(world_pose.position[:2])))
                    except ValueError:
                        localization_rejected = True
                for label in ("all", uav):
                    counter = counters[class_name][label]
                    counter["projected_frames"] += 1
                    counter["short_sides_px"].append(float(short_side))
                    counter["distances_m"].append(distance)
                    counter["best_ious"].append(float(best_iou))
                    counter["edge_clipped_frames"] += int(edge)
                    counter["usable_6px_frames"] += int(not edge and short_side >= 6.0)
                    counter["usable_12px_frames"] += int(not edge and short_side >= 12.0)
                    counter["same_class_detection_frames"] += int(bool(detections))
                    counter["iou_0_10_frames"] += int(best_iou >= 0.10)
                    counter["iou_0_30_frames"] += int(best_iou >= 0.30)
                    counter["iou_0_50_frames"] += int(best_iou >= 0.50)
                    if best_confidence is not None and best_iou >= 0.10:
                        counter["best_confidences"].append(best_confidence)
                    if localization_error is not None:
                        counter["matched_localization_errors_m"].append(
                            localization_error)
                        counter["matched_ground_ranges_m"].append(
                            localization_ground_range)
                    counter["matched_projection_rejections"] += int(
                        localization_rejected)
    return {
        "schema_version": 1,
        "authorization": AUTHORIZATION,
        "sync_rejected_frames": sync_rejected,
        "warning": "Truth projection does not resolve visual occlusion.",
        "classes": {
            class_name: {
                label: _summarize(counter)
                for label, counter in rows.items()
            }
            for class_name, rows in counters.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    parser.add_argument(
        "--bounds", type=Path,
        default=ROOT / "src/zhihang_perception_dataset/config/model_bounds.yaml",
    )
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    report = audit(args.team_bag, args.truth_bag, args.bounds)
    atomic_write(
        args.output,
        (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
