#!/usr/bin/env python3
"""Simulate three-UAV lane sweeps against recorded or synthetic dynamic truth.

This development tool answers one question before spending a 35-minute
campaign: for a candidate lane plan, how often and how early would each
dynamic target enter a camera with a usable (>=12 px) projection?

The vehicle model is intentionally simple:
  * constant cruise speed along lane and transit polylines;
  * body yaw aligned with travel direction, fixed -28.3 deg forward pitch;
  * the same nadir camera mount used by the runtime localizer.

It never reads simulator truth at runtime; it replays the recorded offline
truth bag (or synthetic random walks) against a deterministic plan.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "offline_eval"))
sys.path.insert(0, str(ROOT / "tools" / "p2_campaign"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_perception_dataset" / "src"))
sys.path.insert(0, str(ROOT / "src" / "zhihang_target_fusion" / "src"))

from build_offline_truth_proposals import read_inputs, xyz, xyzw  # noqa: E402
from zhihang_perception_dataset.geometry import (  # noqa: E402
    CameraModel,
    project_aabb,
    quaternion_matrix,
)
from zhihang_target_fusion.frame_transform import (  # noqa: E402
    quaternion_from_rpy,
    quaternion_multiply,
)
import yaml  # noqa: E402


SEARCH_ALTITUDE_M = 26.0
BODY_PITCH_FWD_DEG = -28.3
MOUNT_RPY = (0.0, 1.5707963, 0.0)
CAMERA_NEAR = 0.1
MODEL_BOUNDS = ROOT / "src" / "zhihang_perception_dataset" / "config" / "model_bounds.yaml"
DYNAMIC_CLASSES = ("suv_camo", "person_red")


def _quaternion_from_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    half = angle_rad * 0.5
    return np.asarray(
        (axis[0] * math.sin(half), axis[1] * math.sin(half),
         axis[2] * math.sin(half), math.cos(half)),
        dtype=np.float64,
    )


def camera_pose_from_body(
    position: Sequence[float], yaw_rad: float, pitch_fwd_deg: float = BODY_PITCH_FWD_DEG,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the world camera pose for a simulated body pose.

    The body frame matches the runtime calibrator: yaw is the map yaw of the
    vehicle and pitch_fwd_deg is the forward-down body pitch during cruise.
    """
    body_quaternion = quaternion_from_rpy(0.0, math.radians(pitch_fwd_deg), yaw_rad)
    camera_quaternion = quaternion_multiply(body_quaternion, quaternion_from_rpy(*MOUNT_RPY))
    body_position = np.asarray(position, dtype=np.float64)
    mount_offset = quaternion_matrix(body_quaternion) @ np.asarray((0.0, 0.0, -0.03))
    return body_position + mount_offset, camera_quaternion


class SimulatedUav:
    """Piecewise-linear vehicle path with constant speed and cruise yaw."""

    def __init__(
        self,
        uav_index: int,
        waypoints: Sequence[Tuple[float, float, float]],
        speed_mps: float,
        start_offset_sec: float = 0.0,
    ) -> None:
        self.uav_index = int(uav_index)
        self.speed_mps = float(speed_mps)
        self.start_offset_sec = float(start_offset_sec)
        points = [tuple(float(v) for v in point) for point in waypoints]
        if len(points) < 2:
            raise ValueError("a simulated route needs at least two waypoints")
        self.points = tuple(points)
        segment_lengths = []
        cumulative = [0.0]
        for first, second in zip(points, points[1:]):
            length = float(np.linalg.norm(np.asarray(second) - np.asarray(first)))
            if length <= 0.0:
                raise ValueError("degenerate route segment")
            segment_lengths.append(length)
            cumulative.append(cumulative[-1] + length)
        self.segment_lengths = tuple(segment_lengths)
        self.cumulative = tuple(cumulative)
        self.total_length = float(cumulative[-1])
        self._segment_vectors = tuple(
            (np.asarray(second) - np.asarray(first))
            for first, second in zip(points, points[1:])
        )

    def position_at(self, sim_time_sec: float) -> Tuple[Tuple[float, float, float], float]:
        """Return (position, yaw_rad) at simulation time (before offset)."""
        t = sim_time_sec - self.start_offset_sec
        if t <= 0.0:
            point = self.points[0]
            yaw = math.atan2(self._segment_vectors[0][1], self._segment_vectors[0][0])
            return point, yaw
        if t >= self.total_length / self.speed_mps:
            point = self.points[-1]
            yaw = math.atan2(
                self._segment_vectors[-1][1], self._segment_vectors[-1][0]
            )
            return point, yaw
        distance = t * self.speed_mps
        index = bisect.bisect_right(self.cumulative, distance) - 1
        segment_distance = distance - self.cumulative[index]
        segment_length = self.segment_lengths[index]
        ratio = segment_distance / segment_length
        vector = self._segment_vectors[index]
        position = np.asarray(self.points[index]) + ratio * vector
        yaw = math.atan2(vector[1], vector[0])
        return tuple(float(v) for v in position), yaw


def build_v3_route(speed_mps: float = 9.5) -> Dict[int, SimulatedUav]:
    """Return the current p2-full-coverage-v3 lane plan as simulated vehicles."""
    bands = {
        2: (-900.0, -300.0),
        1: (-300.0, 300.0),
        0: (300.0, 900.0),
    }
    visit_order = {
        0: (0, 1, 3, 6, 7, 5, 4, 2),
        1: (0, 1, 3, 6, 7, 5, 4, 2),
        2: (7, 6, 4, 1, 0, 2, 3, 5),
    }
    vehicles = {}
    for uav_index in (0, 1, 2):
        y_min, y_max = bands[uav_index]
        lane_spacing = (y_max - y_min) / 8.0
        waypoints: List[Tuple[float, float, float]] = []
        previous_end: Tuple[float, float, float] | None = None
        for lane_id, physical_lane_id in enumerate(visit_order[uav_index]):
            y = y_min + (physical_lane_id + 0.5) * lane_spacing
            start_x, end_x = (120.0, 1880.0) if lane_id % 2 == 0 else (1880.0, 120.0)
            start = (start_x, y, SEARCH_ALTITUDE_M)
            end = (end_x, y, SEARCH_ALTITUDE_M)
            if previous_end is not None:
                waypoints.append((start[0], start[1], start[2]))
            else:
                waypoints.append(start)
            waypoints.append(end)
            previous_end = end
        vehicles[uav_index] = SimulatedUav(uav_index, waypoints, speed_mps)
    return vehicles


def build_v4_route(speed_mps: float = 9.5) -> Dict[int, SimulatedUav]:
    """Return the audited v4 route with a time-staggered middle band."""
    bands = {
        2: (-900.0, -300.0),
        1: (-300.0, 300.0),
        0: (300.0, 900.0),
    }
    visit_order = {
        0: (0, 1, 3, 6, 7, 5, 4, 2),
        1: (7, 6, 3, 1, 0, 2, 4, 5),
        2: (7, 6, 4, 1, 0, 2, 3, 5),
    }
    return build_custom_route(bands, 8, visit_order, speed_mps)


def build_v5_route(speed_mps: float = 16.0) -> Dict[int, SimulatedUav]:
    """Return v4 static coverage followed by the vertical dynamic crosshatch."""
    base = build_v4_route(speed_mps)
    crosshatch = {
        0: (200.0, 800.0, 1400.0),
        1: (400.0, 1000.0, 1600.0),
        2: (600.0, 1200.0, 1800.0),
    }
    output = {}
    for uav_index, vehicle in base.items():
        points = list(vehicle.points)
        for cross_index, x in enumerate(crosshatch[uav_index]):
            start_y, end_y = (
                (-900.0, 900.0) if cross_index % 2 == 0
                else (900.0, -900.0)
            )
            points.extend(((x, start_y, SEARCH_ALTITUDE_M),
                           (x, end_y, SEARCH_ALTITUDE_M)))
        output[uav_index] = SimulatedUav(uav_index, points, speed_mps)
    return output


def apply_start_offsets(
    vehicles: Dict[int, SimulatedUav], offsets: Dict[int, float]
) -> Dict[int, SimulatedUav]:
    """Return vehicles with per-UAV start offsets applied."""
    return {
        uav_index: SimulatedUav(
            uav_index, vehicle.points, vehicle.speed_mps,
            start_offset_sec=offsets.get(uav_index, 0.0),
        )
        for uav_index, vehicle in vehicles.items()
    }


def build_custom_route(
    bands: Dict[int, Tuple[float, float]],
    lane_count: int,
    visit_orders: Dict[int, Sequence[int]],
    speed_mps: float,
    x_lo: float = 120.0,
    x_hi: float = 1880.0,
) -> Dict[int, SimulatedUav]:
    """Build a route from an explicit band/lane/order specification."""
    vehicles = {}
    for uav_index, (y_min, y_max) in bands.items():
        lane_spacing = (y_max - y_min) / float(lane_count)
        waypoints: List[Tuple[float, float, float]] = []
        previous_end = None
        for lane_id, physical_lane_id in enumerate(visit_orders[uav_index]):
            y = y_min + (physical_lane_id + 0.5) * lane_spacing
            start_x, end_x = (x_lo, x_hi) if lane_id % 2 == 0 else (x_hi, x_lo)
            start = (start_x, y, SEARCH_ALTITUDE_M)
            end = (end_x, y, SEARCH_ALTITUDE_M)
            if previous_end is not None:
                waypoints.append(start)
            else:
                waypoints.append(start)
            waypoints.append(end)
            previous_end = end
        vehicles[uav_index] = SimulatedUav(uav_index, waypoints, speed_mps)
    return vehicles


def load_truth_tracks(truth_bag: Path) -> Dict[str, List[Tuple[float, np.ndarray]]]:
    """Read dynamic target positions from a recorded offline truth bag."""
    _, _, _, truths = read_inputs(str(truth_bag), str(truth_bag))
    tracks: Dict[str, List[Tuple[float, np.ndarray]]] = {
        class_name: [] for class_name in DYNAMIC_CLASSES
    }
    for stamp_ns, pose_dict in truths:
        for class_name in DYNAMIC_CLASSES:
            pose = pose_dict.get(class_name)
            if pose is None:
                continue
            tracks[class_name].append(
                (stamp_ns * 1e-9, np.asarray((pose.position.x, pose.position.y, pose.position.z)))
            )
    return tracks


def count_usable_frames(
    vehicles: Dict[int, SimulatedUav],
    tracks: Dict[str, List[Tuple[float, np.ndarray]]],
    camera: CameraModel,
    bounds: Dict[str, Tuple[Sequence[float], Sequence[float]]],
    min_short_side_px: float = 12.0,
) -> Dict[str, object]:
    """Count usable projections of each dynamic target over the route."""
    result = {}
    for class_name, samples in tracks.items():
        usable = 0
        projected = 0
        frames = []
        first_detection = None
        last_detection = None
        for sim_time, target_position in samples:
            for uav_index, vehicle in vehicles.items():
                position, yaw = vehicle.position_at(sim_time)
                camera_position, camera_quaternion = camera_pose_from_body(position, yaw)
                orientation = np.asarray((0.0, 0.0, 0.0, 1.0))
                try:
                    box = project_aabb(
                        camera, camera_position, camera_quaternion,
                        target_position, orientation,
                        bounds[class_name][0], bounds[class_name][1],
                    )
                except ValueError:
                    continue
                if box is None:
                    continue
                projected += 1
                short_side = min(box.xmax - box.xmin, box.ymax - box.ymin)
                edge = bool(
                    box.xmin <= 2.0 or box.ymin <= 2.0
                    or box.xmax >= camera.width - 2.0
                    or box.ymax >= camera.height - 2.0
                )
                if not edge and short_side >= min_short_side_px:
                    usable += 1
                    if first_detection is None:
                        first_detection = sim_time
                    last_detection = sim_time
                    frames.append(sim_time)
        # Bursts: gaps larger than 5 s separate contact episodes.
        bursts = 0
        previous = None
        for stamp in frames:
            if previous is None or stamp - previous > 5.0:
                bursts += 1
            previous = stamp
        result[class_name] = {
            "projected_frames": projected,
            "usable_12px_frames": usable,
            "bursts": bursts,
            "first_detection_sec": first_detection,
            "last_detection_sec": last_detection,
            "detection_span_sec": (
                None if first_detection is None else last_detection - first_detection
            ),
        }
    return result


def synthetic_random_walk(
    rng: np.random.Generator,
    x0: float,
    y0: float,
    x_limits: Tuple[float, float],
    y_limits: Tuple[float, float],
    speed_mps: float = 1.0,
    heading_noise_rad: float = 0.16,
    dt_sec: float = 1.0,
    sample_count: int = 1910,
) -> Tuple[List[float], List[float]]:
    """Correlated random walk with soft boundary steering.

    Parameters are calibrated from the two recorded qualification runs:
    ~1 m/s speed with 60+ second heading correlation and region-locked bounds.
    """
    xs = [float(x0)]
    ys = [float(y0)]
    x, y = float(x0), float(y0)
    heading = rng.uniform(0.0, 2.0 * math.pi)
    margin = 60.0
    for _ in range(sample_count):
        heading += rng.normal(0.0, heading_noise_rad)
        vx = speed_mps * math.cos(heading)
        vy = speed_mps * math.sin(heading)
        if x < x_limits[0] + margin:
            vx += (x_limits[0] + margin - x) * 0.08
        elif x > x_limits[1] - margin:
            vx -= (x - (x_limits[1] - margin)) * 0.08
        if y < y_limits[0] + margin:
            vy += (y_limits[0] + margin - y) * 0.08
        elif y > y_limits[1] - margin:
            vy -= (y - (y_limits[1] - margin)) * 0.08
        x += vx * dt_sec
        y += vy * dt_sec
        xs.append(x)
        ys.append(y)
    return xs, ys


def run_synthetic_batch(
    seed: int,
    layout_count: int,
    speed_mps: float,
    start_offsets: Dict[int, float],
    t_start: float = 1220.0,
    t_end: float = 3130.0,
    dt_sec: float = 1.0,
    route_name: str = "v4",
) -> Dict[str, object]:
    """Aggregate v3 detection statistics over randomized dynamic layouts."""
    camera = CameraModel(1280, 720, 369.502083, 369.502083, 640.0, 360.0, CAMERA_NEAR)
    raw = yaml.safe_load(MODEL_BOUNDS.read_text(encoding="utf-8"))["models"]
    bounds = {name: (row["min"], row["max"]) for name, row in raw.items()}
    rng = np.random.default_rng(seed)
    per_target = {class_name: [] for class_name in DYNAMIC_CLASSES}
    for layout_index in range(layout_count):
        suv_x0 = rng.uniform(500.0, 1500.0)
        suv_y0 = rng.uniform(-790.0, -220.0)
        per_x0 = rng.uniform(600.0, 1450.0)
        per_y0 = rng.uniform(330.0, 830.0)
        suv_x, suv_y = synthetic_random_walk(
            rng, suv_x0, suv_y0, (500.0, 1700.0), (-830.0, -130.0)
        )
        per_x, per_y = synthetic_random_walk(
            rng, per_x0, per_y0, (600.0, 1700.0), (280.0, 870.0)
        )
        timestamps = np.arange(t_start, t_end, dt_sec)
        tracks = {
            "suv_camo": [
                (float(t), np.asarray((suv_x[min(i, len(suv_x) - 1)], suv_y[min(i, len(suv_y) - 1)], 0.2)))
                for i, t in enumerate(timestamps)
            ],
            "person_red": [
                (float(t), np.asarray((per_x[min(i, len(per_x) - 1)], per_y[min(i, len(per_y) - 1)], 0.2)))
                for i, t in enumerate(timestamps)
            ],
        }
        route_builder = {
            "v3": build_v3_route,
            "v4": build_v4_route,
            "v5": build_v5_route,
        }[route_name]
        vehicles = apply_start_offsets(route_builder(speed_mps), start_offsets)
        counts = count_usable_frames(vehicles, tracks, camera, bounds)
        for class_name in DYNAMIC_CLASSES:
            row = counts[class_name]
            per_target[class_name].append(
                {
                    "usable_frames": int(row["usable_12px_frames"]),
                    "first_detection_sec": row["first_detection_sec"],
                    "bursts": int(row["bursts"]),
                }
            )
    summary = {}
    for class_name in DYNAMIC_CLASSES:
        rows = per_target[class_name]
        firsts = [float(row["first_detection_sec"]) for row in rows if row["first_detection_sec"] is not None]
        summary[class_name] = {
            "layout_count": layout_count,
            "p_zero": float(sum(1 for row in rows if row["usable_frames"] == 0)) / layout_count,
            "usable_frames_median": float(np.median([row["usable_frames"] for row in rows])),
            "first_detection_sec_median": float(np.median(firsts)) if firsts else None,
            "first_detection_sec_p90": float(np.percentile(firsts, 90.0)) if firsts else None,
            "late_or_missing_after_2600": float(
                sum(1 for row in rows if row["first_detection_sec"] is None or row["first_detection_sec"] > 2600.0)
            ) / layout_count,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--truth-bag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-mps", type=float, default=9.5)
    parser.add_argument("--lane-count", type=int, default=8)
    parser.add_argument("--route", choices=("v3", "v4", "v5", "custom"), default="v5")
    parser.add_argument("--min-short-side-px", type=float, default=12.0)
    parser.add_argument(
        "--start-offsets",
        type=str,
        default="",
        help="comma-separated uav:seconds pairs, e.g. 0:1261.1,1:1236.1,2:1280.2",
    )
    parser.add_argument(
        "--synthetic-layouts",
        type=int,
        default=0,
        help="when positive, run this many synthetic random walks instead of a truth bag",
    )
    parser.add_argument("--seed", type=int, default=20260812)
    args = parser.parse_args()
    if not args.output.parent.exists():
        raise SystemExit("output parent directory does not exist")
    if args.output.exists():
        raise SystemExit("output already exists; refusing to overwrite")
    if args.lane_count != 8:
        raise SystemExit("--lane-count other than 8 requires --route custom")
    offsets = {}
    if args.start_offsets:
        for item in args.start_offsets.split(","):
            uav, sec = item.split(":")
            offsets[int(uav)] = float(sec)
    if args.synthetic_layouts > 0:
        counts = run_synthetic_batch(
            args.seed,
            args.synthetic_layouts,
            args.speed_mps,
            offsets,
            route_name=args.route,
        )
        report = {
            "schema_version": 2,
            "mode": "synthetic_random_walks",
            "route": args.route,
            "speed_mps": args.speed_mps,
            "layout_count": args.synthetic_layouts,
            "seed": args.seed,
            "start_offsets": offsets,
            "summary": counts,
        }
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    vehicles = {
        "v3": build_v3_route,
        "v4": build_v4_route,
        "v5": build_v5_route,
    }.get(args.route, build_v4_route)(args.speed_mps)
    if offsets:
        vehicles = apply_start_offsets(vehicles, offsets)
    tracks = load_truth_tracks(args.truth_bag)
    camera = CameraModel(1280, 720, 369.502083, 369.502083, 640.0, 360.0, CAMERA_NEAR)
    raw = yaml.safe_load(MODEL_BOUNDS.read_text(encoding="utf-8"))["models"]
    bounds = {name: (row["min"], row["max"]) for name, row in raw.items()}
    report = {
        "schema_version": 1,
        "route": args.route,
        "speed_mps": args.speed_mps,
        "lane_count": args.lane_count,
        "min_short_side_px": args.min_short_side_px,
        "start_offsets": offsets,
        "counts": count_usable_frames(vehicles, tracks, camera, bounds, args.min_short_side_px),
    }
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
