#!/usr/bin/env python3
"""Export review overlays for every projected ``person_red`` frame.

Qualification bags normally omit pixels.  In that case this tool creates an
explicit coordinate canvas (not a fabricated camera image) and records that
fact in both the frame metadata and report.  Development bags containing the
authorized inference-image topic produce true image overlays.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
import io
import json
import math
from pathlib import Path
import shutil
import sys

from PIL import Image, ImageDraw
import rosbag


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "p2_campaign"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_perception_dataset" / "src"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_target_fusion" / "src"))

from build_offline_truth_proposals import (  # noqa: E402
    camera_world_pose,
    load_bounds,
    read_inputs,
    xyz,
    xyzw,
)
from debug_frame_handoff import atomic_write  # noqa: E402
from zhihang_perception_dataset.geometry import CameraModel, project_aabb  # noqa: E402


AUTHORIZATION = "EVALUATE_BAG_ONLY"
CLASS_NAME = "person_red"
DETECTION_TOPICS = {
    "/team/perception/uav{}/detections".format(index): "uav{}".format(index)
    for index in range(3)
}
IMAGE_TOPICS = {
    "/team/qualification/uav{}/inference_image/compressed".format(index):
        "uav{}".format(index)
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
            return None
        selected = min(candidates, key=lambda row: abs(int(row[0]) - int(target_ns)))
        return selected[1] if abs(int(selected[0]) - int(target_ns)) <= max_gap_ns else None


def stamp_ns(message):
    return int(message.header.stamp.secs) * 1_000_000_000 + int(message.header.stamp.nsecs)


def iou(first, second):
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1))
    union = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1)
             - intersection)
    return intersection / union if union > 0.0 else 0.0


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    return ordered[min(len(ordered) - 1, int(math.ceil(fraction * len(ordered))) - 1)]


def draw_overlay(record, jpeg):
    width, height = record["image_size"]
    if jpeg is None:
        image = Image.new("RGB", (width, height), (42, 42, 42))
        draw = ImageDraw.Draw(image)
        draw.text((16, 14), "PIXELS NOT RECORDED IN QUALIFICATION BAG", fill=(255, 220, 80))
        draw.text((16, 34), "Coordinate-only evidence canvas", fill=(230, 230, 230))
    else:
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        draw = ImageDraw.Draw(image)
    truth = record["truth_box_xyxy"]
    draw.rectangle(tuple(truth), outline=(0, 255, 0), width=4)
    for detection in record["model_boxes"]:
        draw.rectangle(tuple(detection["xyxy"]), outline=(255, 40, 40), width=3)
        draw.text((detection["xyxy"][0], max(0, detection["xyxy"][1] - 16)),
                  "model {:.2f}".format(detection["confidence"]), fill=(255, 80, 80))
    draw.text((16, height - 42), "GREEN truth projection | RED model detection",
              fill=(245, 245, 245))
    return image


def export(team_bag, truth_bag, output, bounds_path, max_gap_ns):
    bounds = load_bounds(bounds_path)
    poses, infos, transforms, truths = read_inputs(team_bag, truth_bag)
    pose_indices = {uav: NearestIndex(rows) for uav, rows in poses.items()}
    truth_index = NearestIndex(truths)
    records = []
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(DETECTION_TOPICS)):
            uav = DETECTION_TOPICS[topic]
            current_stamp = stamp_ns(message)
            pose = pose_indices[uav].nearest(current_stamp, max_gap_ns)
            truth = truth_index.nearest(current_stamp, max_gap_ns)
            if pose is None or truth is None or CLASS_NAME not in truth:
                continue
            if uav not in infos or uav not in transforms:
                continue
            info = infos[uav]
            camera = CameraModel(
                int(info.width), int(info.height), float(info.K[0]),
                float(info.K[4]), float(info.K[2]), float(info.K[5]))
            camera_position, camera_quaternion = camera_world_pose(pose, transforms[uav])
            target = truth[CLASS_NAME]
            projected = project_aabb(
                camera, camera_position, camera_quaternion,
                xyz(target.position), xyzw(target.orientation),
                bounds[CLASS_NAME][0], bounds[CLASS_NAME][1])
            if projected is None:
                continue
            truth_box = [projected.xmin, projected.ymin, projected.xmax, projected.ymax]
            truth_center = [0.5 * (projected.xmin + projected.xmax),
                            0.5 * (projected.ymin + projected.ymax)]
            model_boxes = []
            for item in message.detections:
                if str(item.class_name) != CLASS_NAME:
                    continue
                box = [float(item.x1), float(item.y1), float(item.x2), float(item.y2)]
                center = [0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])]
                model_boxes.append({
                    "confidence": float(item.confidence),
                    "xyxy": box,
                    "center_xy": center,
                    "center_delta_from_truth_px": [
                        center[0] - truth_center[0], center[1] - truth_center[1]],
                    "iou_with_truth": iou(truth_box, box),
                })
            records.append({
                "uav_id": uav,
                "stamp_ns": current_stamp,
                "image_size": [camera.width, camera.height],
                "truth_box_xyxy": truth_box,
                "truth_center_xy": truth_center,
                "model_boxes": model_boxes,
                "camera_position_world": [float(value) for value in camera_position],
                "target_position_world": [float(value) for value in xyz(target.position)],
            })

    wanted = {(row["uav_id"], row["stamp_ns"]) for row in records}
    images = {}
    with rosbag.Bag(str(team_bag), "r") as bag:
        available = set(bag.get_type_and_topic_info().topics)
        topics = [topic for topic in IMAGE_TOPICS if topic in available]
        if topics:
            for topic, message, _ in bag.read_messages(topics=topics):
                key = (IMAGE_TOPICS[topic], stamp_ns(message))
                if key in wanted:
                    images[key] = bytes(message.data)

    if output.exists():
        raise ValueError("output already exists; refusing to overwrite evidence")
    output.mkdir(parents=True)
    metadata = []
    deltas_x, deltas_y, best_ious = [], [], []
    with_detection = 0
    for index, record in enumerate(records, 1):
        key = (record["uav_id"], record["stamp_ns"])
        jpeg = images.get(key)
        record["image_available"] = jpeg is not None
        record["overlay_kind"] = "camera_image" if jpeg is not None else "coordinate_canvas"
        relative = "overlays/{:03d}_{}_{}.png".format(index, *key)
        record["overlay"] = relative
        if record["model_boxes"]:
            with_detection += 1
            nearest = min(
                record["model_boxes"],
                key=lambda row: math.hypot(*row["center_delta_from_truth_px"]))
            deltas_x.append(nearest["center_delta_from_truth_px"][0])
            deltas_y.append(nearest["center_delta_from_truth_px"][1])
            best_ious.append(max(row["iou_with_truth"] for row in record["model_boxes"]))
        canvas = draw_overlay(record, jpeg)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp.png")
        canvas.save(str(temporary), format="PNG")
        temporary.replace(destination)
        metadata.append(record)
    atomic_write(output / "frames.jsonl", b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode("utf-8") for row in metadata))
    report = {
        "schema_version": 1,
        "projected_frames": len(records),
        "frames_with_person_red_detection": with_detection,
        "camera_images_available": len(images),
        "coordinate_canvases": len(records) - len(images),
        "nearest_model_center_delta_px": {
            "dx_median": percentile(deltas_x, 0.5),
            "dy_median": percentile(deltas_y, 0.5),
            "absolute_dx_p90": percentile([abs(value) for value in deltas_x], 0.9),
            "absolute_dy_p90": percentile([abs(value) for value in deltas_y], 0.9),
        },
        "best_iou": {"median": percentile(best_ious, 0.5),
                     "max": max(best_ious) if best_ious else None},
        "conclusion": (
            "pixel review available" if images else
            "qualification bag contains no image topic; overlays are coordinate evidence only"
        ),
    }
    atomic_write(output / "report.json",
                 (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--bounds", type=Path, default=(
        ROOT / "src/zhihang_perception_dataset/config/model_bounds.yaml"))
    parser.add_argument("--max-gap-ms", type=float, default=100.0)
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.max_gap_ms <= 0.0 or args.max_gap_ms > 250.0:
        parser.error("max gap must be in (0, 250] ms")
    report = export(args.team_bag.resolve(), args.truth_bag.resolve(),
                    args.output.resolve(), args.bounds.resolve(),
                    int(args.max_gap_ms * 1e6))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
