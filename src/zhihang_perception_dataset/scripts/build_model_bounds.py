#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import yaml

from zhihang_perception_dataset.bounds import mesh_bounds
from zhihang_perception_dataset.models import MODEL_SPECS


ROOTS = (Path("/home/exusiai/.gazebo/models"),
         Path("/home/exusiai/PX4_Firmware/Tools/sitl_gazebo/models"),
         Path("/home/exusiai/XTDrone/sitl_config/models"))


def resolve(uri: str) -> Path:
    relative = uri[len("model://"):] if uri.startswith("model://") else uri
    for root in ROOTS:
        candidate = root / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(uri)


def rotation_pose(pose):
    x, y, z, roll, pitch, yaw = pose
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])
    matrix[:3, 3] = (x, y, z)
    return matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models = {}
    for name, (uri, scale, pose) in MODEL_SPECS.items():
        if name not in ("person_yellow", "suv", "ambulance", "fire_truck_negative"):
            lo, hi = mesh_bounds(resolve(uri), scale, rotation_pose(pose))
            models[name] = {"min": [float(x) for x in lo], "max": [float(x) for x in hi], "source": uri}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(yaml.safe_dump({"models": models}, sort_keys=False))
    print(args.output)


if __name__ == "__main__":
    main()
