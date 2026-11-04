"""Fail-closed validation for immutable P2 evidence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterable, Mapping, Optional, Tuple


AUTHORIZATION_TOKEN = "EVALUATE_BAG_ONLY"


class EvidenceError(RuntimeError):
    """Raised when evidence cannot be proven closed and internally consistent."""


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_open_by_process(path: Path) -> bool:
    target = str(path.resolve())
    proc = Path("/proc")
    if not proc.exists():
        return False
    for fd_dir in proc.glob("[0-9]*/fd"):
        try:
            for fd in fd_dir.iterdir():
                try:
                    if os.path.realpath(str(fd)) == target:
                        return True
                except OSError:
                    continue
        except (OSError, PermissionError):
            continue
    return False


def _manifest_digest_map(manifest: Mapping[str, object]) -> Dict[str, str]:
    raw = manifest.get("evidence_sha256", {})
    if not isinstance(raw, Mapping):
        raise EvidenceError("manifest evidence_sha256 must be an object")
    result: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str) or len(value) != 64:
            raise EvidenceError("manifest contains an invalid evidence digest")
        result[key] = value.lower()
    return result


def validate_evidence(
    team_bag: Path,
    truth_bag: Path,
    manifest_path: Path,
    authorization: str,
    *,
    stable_age_sec: float = 2.0,
    now: Optional[float] = None,
) -> Tuple[Mapping[str, object], Mapping[str, str]]:
    """Validate closed bags, token, manifest and optional recorded hashes."""

    if authorization != AUTHORIZATION_TOKEN:
        raise EvidenceError("offline truth authorization token is invalid")
    paths = (Path(team_bag), Path(truth_bag), Path(manifest_path))
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise EvidenceError("evidence must be a regular non-symlink file: {}".format(path))
        if path.stat().st_size <= 0:
            raise EvidenceError("evidence file is empty: {}".format(path))
        if _is_open_by_process(path):
            raise EvidenceError("evidence is still open by a process: {}".format(path))
    current = time.time() if now is None else float(now)
    if any(current - path.stat().st_mtime < stable_age_sec for path in paths):
        raise EvidenceError("evidence has not remained closed long enough")

    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise EvidenceError("manifest is not valid JSON: {}".format(exc))
    if not isinstance(manifest, Mapping):
        raise EvidenceError("manifest root must be an object")
    if int(manifest.get("schema_version", 0)) < 2:
        raise EvidenceError("P2 evidence requires manifest schema_version >= 2")

    declared = _manifest_digest_map(manifest)
    calculated = {
        "team_bag": sha256_file(Path(team_bag)),
        "truth_bag": sha256_file(Path(truth_bag)),
    }
    for key, digest in calculated.items():
        if key in declared and declared[key] != digest:
            raise EvidenceError("{} SHA256 disagrees with manifest".format(key))
    return manifest, calculated


def require_topics(available: Iterable[str], required: Iterable[str]) -> None:
    present = set(available)
    missing = sorted(set(required) - present)
    if missing:
        raise EvidenceError("bag is missing required topics: " + ", ".join(missing))
