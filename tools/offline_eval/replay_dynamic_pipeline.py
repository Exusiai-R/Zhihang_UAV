#!/usr/bin/env python3
"""Replay the production dynamic geometry/tracker against a closed bag."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
import math
from pathlib import Path
import sys

import rosbag
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/p2_campaign"))
sys.path.insert(0, str(ROOT / "src/zhihang_target_fusion/src"))

from build_offline_truth_proposals import read_inputs  # noqa: E402
from audit_dynamic_detection_visibility import NearestIndex, world_body_pose  # noqa: E402
from zhihang_target_fusion.dynamic_continuity import DynamicOutputContinuity  # noqa: E402
from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement, DynamicTargetTracker  # noqa: E402
from zhihang_target_fusion.geometry import CameraIntrinsics, CameraMount, apparent_box_diagonal_m, pixel_to_ground  # noqa: E402
from zhihang_target_fusion.observation_gate import ObservationGate  # noqa: E402
from zhihang_target_fusion.output_policy import select_dynamic_outputs  # noqa: E402
from zhihang_target_fusion.spatiotemporal_gate import SpatiotemporalMotionGate  # noqa: E402


AUTHORIZATION = "EVALUATE_BAG_ONLY"
CLASSES = {6: "suv_camo", 7: "person_red"}
TOPICS = {
    "/team/perception/uav{}/detections".format(index): "uav{}".format(index)
    for index in range(3)
}


def nearest_truth(rows, stamps, stamp_ns, tolerance_ns=150_000_000):
    position = bisect_left(stamps, stamp_ns)
    candidates = rows[max(0, position - 1):min(len(rows), position + 1)]
    if not candidates:
        return None
    selected = min(candidates, key=lambda row: abs(row[0] - stamp_ns))
    return selected[1] if abs(selected[0] - stamp_ns) <= tolerance_ns else None


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(math.ceil(len(ordered) * fraction)) - 1))]


def replay(
    team_bag,
    truth_bag,
    localizer_config,
    fusion_config,
    min_displacement_override=None,
):
    local = yaml.safe_load(localizer_config.read_text())
    fusion = yaml.safe_load(fusion_config.read_text())
    poses, infos, transforms, truths = read_inputs(team_bag, truth_bag)
    pose_indices = {uav: NearestIndex(rows) for uav, rows in poses.items()}
    truth_stamps = [row[0] for row in truths]
    gates = {
        uav: ObservationGate(
            world_bounds_xy=local["search_bounds_xy"],
            maximum_speed_by_class_mps=local["dynamic_maximum_speed_by_class_mps"],
            jump_slack_m=local["dynamic_jump_slack_m"],
            reset_after_sec=local["dynamic_jump_reset_sec"],
        ) for uav in poses
    }
    tracker = DynamicTargetTracker(
        process_acceleration_std=fusion["dynamic_process_acceleration_std"],
        initial_velocity_std=fusion["dynamic_initial_velocity_std"],
        mahalanobis_gate_sq=fusion["dynamic_mahalanobis_gate_sq"],
        confirm_hits=fusion["confirm_hits"],
        max_misses=fusion["dynamic_max_misses"],
        max_coast_sec=fusion["dynamic_max_coast_sec"],
    )
    continuity = DynamicOutputContinuity(
        fusion["dynamic_output_maximum_reentry_speed_mps"],
        fusion["dynamic_output_reentry_slack_m"],
    )
    spatiotemporal_gate = SpatiotemporalMotionGate(
        cluster_radius_m=float(fusion.get(
            "spatiotemporal_cluster_radius_m", 15.0)),
        min_duration_sec=float(fusion.get(
            "spatiotemporal_min_duration_sec", 3.0)),
        min_duration_by_class_sec=fusion.get(
            "spatiotemporal_min_duration_by_class_sec", {}),
        min_speed_mps=float(fusion.get(
            "spatiotemporal_min_speed_mps", 0.3)),
        max_speed_mps=float(fusion.get(
            "spatiotemporal_max_speed_mps", 2.5)),
        min_straightness=float(fusion.get(
            "spatiotemporal_min_straightness", 0.33)),
        cluster_timeout_sec=float(fusion.get(
            "spatiotemporal_cluster_timeout_sec", 30.0)),
        max_latency_sec=float(fusion.get(
            "spatiotemporal_max_latency_sec", 10.0)),
    )
    ranges = {name: float(local.get("maximum_ground_range_by_class_m", {}).get(
        name, local["maximum_ground_range_m"])) for name in CLASSES.values()}
    offsets = {name: tuple(local.get("localization_pixel_offset_by_class", {}).get(
        name, [0.0, 0.0])) for name in CLASSES.values()}
    heights = local["target_center_height_m"]
    diagonals = local["target_max_apparent_diagonal_m"]
    mount = CameraMount(tuple(local["camera_mount_xyz"]), tuple(local["camera_mount_rpy"]))
    events = []
    with rosbag.Bag(str(team_bag), "r") as bag:
        for topic, message, _ in bag.read_messages(topics=list(TOPICS)):
            events.append((message.header.stamp.to_nsec(), TOPICS[topic], message))
    events.sort(key=lambda row: (row[0], row[1]))
    errors = {name: [] for name in CLASSES.values()}
    stages = {
        name: {
            "detections": 0,
            "geometry_passed": 0,
            "observation_gate_passed": 0,
            "measurement_epochs": 0,
            "peak_track_hits": 0,
            "peak_track_displacement_m": 0.0,
            "confirmed_snapshots": 0,
            "output_policy_snapshots": 0,
            "continuity_passed_snapshots": 0,
            "selected_tracks": [],
        }
        for name in CLASSES.values()
    }
    rejected = {"geometry": 0, "observation_gate": 0, "continuity": 0}
    last_stamp = None
    pending = []

    def process(stamp_ns, measurements):
        if stamp_ns is None:
            return
        measurements = spatiotemporal_gate.filter(stamp_ns, measurements)
        snapshots = tracker.step(stamp_ns, measurements)
        for row in snapshots:
            stage = stages[row.class_name]
            stage["peak_track_hits"] = max(stage["peak_track_hits"], row.hits)
            stage["peak_track_displacement_m"] = max(
                stage["peak_track_displacement_m"],
                math.hypot(
                    row.last_observed_position_xy[0] - row.first_position_xy[0],
                    row.last_observed_position_xy[1] - row.first_position_xy[1],
                ),
            )
            if row.confirmed:
                stage["confirmed_snapshots"] += 1
        selected = select_dynamic_outputs(
            snapshots,
            min_displacement_m=(
                fusion["dynamic_output_min_displacement_m"]
                if min_displacement_override is None
                else float(min_displacement_override)
            ),
            min_displacement_by_class_m=(
                fusion.get("dynamic_output_min_displacement_by_class_m", {})
                if min_displacement_override is None
                else {}
            ),
            max_average_speed_mps=fusion["dynamic_output_max_average_speed_mps"],
            max_average_speed_by_class_mps=fusion.get(
                "dynamic_output_max_average_speed_by_class_mps", {}),
            max_instantaneous_speed_mps=fusion["dynamic_output_max_instantaneous_speed_mps"],
            max_instantaneous_speed_by_class_mps=fusion.get(
                "dynamic_output_max_instantaneous_speed_by_class_mps", {}),
            min_average_speed_mps=fusion.get(
                "dynamic_output_min_average_speed_mps", 0.0),
            min_average_speed_by_class_mps=fusion.get(
                "dynamic_output_min_average_speed_by_class_mps", {}),
            min_hits_by_class=fusion.get(
                "dynamic_output_min_hits_by_class", {}),
        )
        for row in selected:
            displacement = math.hypot(
                row.last_observed_position_xy[0] - row.first_position_xy[0],
                row.last_observed_position_xy[1] - row.first_position_xy[1],
            )
            duration = float(
                row.last_observation_stamp_ns - row.first_stamp_ns) * 1e-9
            stages[row.class_name]["selected_tracks"].append({
                "hits": int(row.hits),
                "displacement_m": round(float(displacement), 2),
                "duration_sec": round(float(duration), 1),
                "avg_speed_mps": round(
                    float(displacement / duration), 3) if duration > 0 else None,
                "first_xy": [round(float(v), 1) for v in row.first_position_xy],
                "last_xy": [
                    round(float(v), 1) for v in row.last_observed_position_xy],
            })
        for row in selected:
            stages[row.class_name]["output_policy_snapshots"] += 1
        before = continuity.rejected
        selected = continuity.filter(selected)
        rejected["continuity"] += continuity.rejected - before
        for row in selected:
            stages[row.class_name]["continuity_passed_snapshots"] += 1
        truth = nearest_truth(truths, truth_stamps, stamp_ns)
        if truth:
            for row in selected:
                target = truth.get(row.class_name)
                if target is not None:
                    errors[row.class_name].append(math.hypot(
                        row.position_xy[0] - target.position.x,
                        row.position_xy[1] - target.position.y))

    for stamp_ns, uav, message in events:
        if last_stamp is not None and stamp_ns != last_stamp:
            process(last_stamp, pending)
            pending = []
        last_stamp = stamp_ns
        pose, _ = pose_indices[uav].nearest(stamp_ns, 100_000_000)
        if pose is None or uav not in infos or uav not in transforms:
            continue
        info = infos[uav]
        intrinsics = CameraIntrinsics(
            info.K[0], info.K[4], info.K[2], info.K[5], info.width, info.height)
        world_pose = world_body_pose(stamp_ns, pose, transforms[uav])
        for detection in message.detections:
            class_id = int(detection.class_id)
            if class_id not in CLASSES or str(detection.class_name) != CLASSES[class_id]:
                continue
            name = CLASSES[class_id]
            stages[name]["detections"] += 1
            offset = offsets[name]
            try:
                result = pixel_to_ground(
                    ((detection.x1 + detection.x2) * 0.5 + offset[0],
                     (detection.y1 + detection.y2) * 0.5 + offset[1]),
                    intrinsics, world_pose, mount,
                    ground_z=local["ground_z"],
                    pixel_sigma=local["pixel_sigma"],
                    base_sigma_m=local["base_sigma_m"],
                    target_center_height_m=heights[name],
                    minimum_downward_component=local["minimum_downward_component"],
                    maximum_ground_range_m=ranges[name],
                )
                apparent = apparent_box_diagonal_m(
                    (detection.x1, detection.y1, detection.x2, detection.y2),
                    intrinsics, result.ray_distance_m)
                if apparent > diagonals[name]:
                    raise ValueError("implausible apparent size")
            except ValueError:
                rejected["geometry"] += 1
                continue
            stages[name]["geometry_passed"] += 1
            decision = gates[uav].evaluate(
                stamp_ns, class_id, name, result.position_enu[:2])
            if not decision.accepted:
                rejected["observation_gate"] += 1
                continue
            stages[name]["observation_gate_passed"] += 1
            stages[name]["measurement_epochs"] += 1
            pending.append(DynamicMeasurement.create(
                stamp_ns, class_id, name, result.position_enu[:2],
                result.covariance_xy, detection.confidence, uav))
    process(last_stamp, pending)
    return {
        "schema_version": 1,
        "rejected": rejected,
        "stages": stages,
        "classes": {
            name: {
                "sample_count": len(values),
                "error_median_m": percentile(values, 0.5),
                "error_p90_m": percentile(values, 0.9),
                "error_max_m": max(values) if values else None,
                "within_8m_rate": (sum(value <= 8.0 for value in values) / len(values)
                                    if values else 0.0),
            } for name, values in errors.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--team-bag", required=True, type=Path)
    parser.add_argument("--truth-bag", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--authorization", required=True)
    parser.add_argument("--min-displacement-m", type=float)
    parser.add_argument("--localizer-config", type=Path, default=(
        ROOT / "src/zhihang_target_fusion/config/localizer_uav0.yaml"))
    parser.add_argument("--fusion-config", type=Path, default=(
        ROOT / "src/zhihang_target_fusion/config/fusion_three_uav.yaml"))
    args = parser.parse_args()
    if args.authorization != AUTHORIZATION:
        parser.error("authorization must be {}".format(AUTHORIZATION))
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite evidence")
    report = replay(
        args.team_bag.resolve(),
        args.truth_bag.resolve(),
        args.localizer_config.resolve(),
        args.fusion_config.resolve(),
        args.min_displacement_m,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name("." + args.output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
