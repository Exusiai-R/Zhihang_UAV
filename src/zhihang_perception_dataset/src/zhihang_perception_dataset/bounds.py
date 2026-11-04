"""Mesh bounds loading with checked YAML fallbacks."""

from pathlib import Path
from typing import Dict, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import yaml


def load_bounds(path: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    payload = yaml.safe_load(Path(path).read_text())
    result = {}
    for name, item in payload["models"].items():
        lo = np.asarray(item["min"], dtype=np.float64)
        hi = np.asarray(item["max"], dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
            raise ValueError(f"invalid bounds for {name}")
        result[name] = (lo, hi)
    return result


def mesh_bounds(mesh_path: Path, scale: Sequence[float], pose_matrix=None):
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError("trimesh is required to regenerate model bounds") from exc
    loaded = trimesh.load(str(mesh_path), force="scene", process=False)
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    bounds = np.asarray(scene.bounds, dtype=np.float64)
    corners = np.array([
        [x, y, z]
        for x in bounds[:, 0]
        for y in bounds[:, 1]
        for z in bounds[:, 2]
    ], dtype=np.float64)
    asset_scale = 1.0
    if Path(mesh_path).suffix.lower() == ".dae":
        # trimesh 4.4 applies the COLLADA scene graph but its assimp-free
        # loader does not consistently apply <asset><unit meter="...">.
        # Gazebo does, so include it explicitly in the audited bounds cache.
        root = ET.parse(str(mesh_path)).getroot()
        unit = root.find("{*}asset/{*}unit")
        if unit is not None:
            asset_scale = float(unit.attrib.get("meter", "1"))
    corners *= np.asarray(scale, dtype=np.float64) * asset_scale
    if pose_matrix is not None:
        homogeneous = np.column_stack((corners, np.ones(len(corners))))
        corners = (np.asarray(pose_matrix) @ homogeneous.T).T[:, :3]
    return corners.min(axis=0), corners.max(axis=0)
