"""Build deterministic flight provenance without importing ROS."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import subprocess
from typing import Dict, Iterable, Mapping, Optional


def sha256_file(path: os.PathLike) -> str:
    candidate = Path(path).expanduser().resolve(strict=True)
    if not candidate.is_file():
        raise ValueError("provenance input is not a regular file: {}".format(candidate))
    digest = hashlib.sha256()
    with candidate.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _command(args, cwd: Optional[Path] = None) -> str:
    result = subprocess.run(
        tuple(args), cwd=str(cwd) if cwd else None, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, universal_newlines=True, timeout=5.0,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("command failed ({}): {}".format(" ".join(args), result.stdout.strip()))
    return result.stdout.strip()


def git_snapshot(workspace: os.PathLike) -> Mapping[str, object]:
    root = Path(workspace).expanduser().resolve(strict=True)
    commit = _command(("git", "rev-parse", "HEAD"), root)
    branch = _command(("git", "rev-parse", "--abbrev-ref", "HEAD"), root)
    status = _command(("git", "status", "--porcelain", "--untracked-files=normal"), root)
    return {"commit": commit, "branch": branch, "dirty": bool(status), "status": status.splitlines()}


def build_run_manifest(
    *,
    run_id: str,
    uav_id: int,
    workspace: os.PathLike,
    effective_parameters: Mapping[str, object],
    provenance_files: Mapping[str, os.PathLike],
    sim_run_id: str = "",
    model_path: Optional[os.PathLike] = None,
) -> Mapping[str, object]:
    if not run_id or isinstance(uav_id, bool) or uav_id not in (0, 1, 2):
        raise ValueError("manifest requires a run_id and uav_id in {0,1,2}")
    hashes: Dict[str, Mapping[str, str]] = {}
    for label, path in sorted(provenance_files.items()):
        candidate = Path(path).expanduser().resolve(strict=True)
        hashes[str(label)] = {"path": str(candidate), "sha256": sha256_file(candidate)}
    if model_path is not None:
        candidate = Path(model_path).expanduser().resolve(strict=True)
        hashes["perception_model"] = {"path": str(candidate), "sha256": sha256_file(candidate)}
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for label, command in (
        ("ros", ("rosversion", "-d")),
        # Starting the Gazebo client binary merely to read its version is
        # expensive on the competition VM and exits 255 even after printing a
        # valid version.  pkg-config reads the same installed library metadata
        # without loading Gazebo plugins or competing with the live simulator.
        ("gazebo", ("pkg-config", "--modversion", "gazebo")),
    ):
        try:
            versions[label] = _command(command).splitlines()[0]
        except Exception as exc:
            versions[label] = "unavailable: {}".format(exc)
    return {
        "schema_version": 2,
        "run_id": run_id,
        "uav_id": uav_id,
        "sim_run_id": str(sim_run_id),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_snapshot(workspace),
        "versions": versions,
        "effective_parameters": dict(effective_parameters),
        "file_sha256": hashes,
    }
