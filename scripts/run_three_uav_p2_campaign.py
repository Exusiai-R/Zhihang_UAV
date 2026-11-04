#!/usr/bin/env python3
"""Run the token-gated P2 three-UAV stack and produce closed evidence.

The runner never modifies official PX4/XTDrone files.  It delegates the cold
official startup and shutdown to ``deploy_zhihang.sh``, owns only team-side
process groups, and refuses to stop the control/watchdog stack unless all three
MAVROS streams freshly prove disarmed + ON_GROUND.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


WORKSPACE = Path(__file__).resolve().parents[1]
P2_TOOLS = WORKSPACE / "tools/p2_campaign"
sys.path.insert(0, str(P2_TOOLS))

from p2_campaign_core import (  # noqa: E402
    ADAPTER_TOKENS,
    CONTROL_TOKENS,
    EXPECTED_MODEL_SHA256,
    FLEET_TOKEN,
    FleetAirborneTracker,
    FULL_CAMPAIGN_MODE,
    MissionCleanupEvidence,
    MissionDispatchEvidence,
    SMOKE_CAMPAIGN_MODE,
    StableReadinessGate,
    TRUTH_TOKEN,
    WATCHDOG_TOKENS,
    VehicleEvidence,
    campaign_mode,
    fleet_cleanup_safe,
    fleet_adapter_cleanup_safe,
    forecast_evidence,
    full_qualification_passed,
    mission_dispatch_ready,
    ready_progress,
    smoke_operational_passed,
    validate_full_flight_artifacts,
)


PLAN_ID = "p2-crosshatch-v5-972779cf5b315bf6"
PLAN_HASH = "972779cf5b315bf6ab047f73e2ceaa4d65c8c9cec5b12feaf0c79f9f82e4c877"
FINAL_REMOTE_MODEL_NAME = "yolo26s_realview_v2_epoch60.onnx"
FINAL_REMOTE_MODEL_SHA256 = (
    "d17a08d93d28d7f988d4f548f2a65ea3ec8ec3013013361132a771577d435fc9"
)
FINAL_REMOTE_MODEL_PATH = (
    WORKSPACE
    / "train_result/8.11/zhihang_model8_v2_realview_train_result_20260811"
    / "models/yolo26s_realview_v2_epoch60.onnx"
)
# The coordinator normally publishes at 2 Hz. Allow a full minute of severe
# VM starvation before treating the whole control stack as gone.
FLEET_PROGRESS_MAX_AGE_SEC = 60.0
DATASET_COLLECTION_MODE = "non_qualification_dataset_collection"
GIB = 1024 ** 3
TEAM_TOPICS = (
    # Vehicle and controller evidence.  Raw images and Gazebo truth are absent.
    "/standard_vtol_0/mavros/state",
    "/standard_vtol_0/mavros/extended_state",
    "/standard_vtol_0/mavros/local_position/pose",
    "/standard_vtol_0/mavros/local_position/velocity_local",
    "/standard_vtol_0/camera/camera_info",
    "/standard_vtol_1/mavros/state",
    "/standard_vtol_1/mavros/extended_state",
    "/standard_vtol_1/mavros/local_position/pose",
    "/standard_vtol_1/mavros/local_position/velocity_local",
    "/standard_vtol_1/camera/camera_info",
    "/standard_vtol_2/mavros/state",
    "/standard_vtol_2/mavros/extended_state",
    "/standard_vtol_2/mavros/local_position/pose",
    "/standard_vtol_2/mavros/local_position/velocity_local",
    "/standard_vtol_2/camera/camera_info",
    # Centralized detector and per-source localization/fusion.
    "/team/perception/ready",
    "/team/perception/status",
    "/team/perception/uav0/detections",
    "/team/perception/uav0/ready",
    "/team/perception/uav0/status",
    "/team/perception/uav1/detections",
    "/team/perception/uav1/ready",
    "/team/perception/uav1/status",
    "/team/perception/uav2/detections",
    "/team/perception/uav2/ready",
    "/team/perception/uav2/status",
    "/team/localization/uav0/observation_batches",
    "/team/localization/uav0/ready",
    "/team/localization/uav0/status",
    "/team/localization/uav0/world_from_local",
    "/team/localization/uav1/observation_batches",
    "/team/localization/uav1/ready",
    "/team/localization/uav1/status",
    "/team/localization/uav1/world_from_local",
    "/team/localization/uav2/observation_batches",
    "/team/localization/uav2/ready",
    "/team/localization/uav2/status",
    "/team/localization/uav2/world_from_local",
    "/team/fusion/ready",
    "/team/fusion/status",
    "/team/fusion/static_targets",
    "/team/fusion/dynamic_tracks",
    "/team/fusion/uav0/ready",
    "/team/fusion/uav0/status",
    "/team/fusion/uav1/ready",
    "/team/fusion/uav1/status",
    "/team/fusion/uav2/ready",
    "/team/fusion/uav2/status",
    "/team/score/static_final",
    "/team/score/dynamic_final",
    # Safety, mission, and fleet transaction evidence.
    "/team/perception/uav0/pipeline_health",
    "/team/perception/uav1/pipeline_health",
    "/team/perception/uav2/pipeline_health",
    "/team/uav0/mission_state",
    "/team/uav0/status",
    "/team/uav0/watchdog/status",
    "/team/uav0/watchdog/tripped",
    "/team/uav0/fleet/status",
    "/team/uav1/mission_state",
    "/team/uav1/status",
    "/team/uav1/watchdog/status",
    "/team/uav1/watchdog/tripped",
    "/team/uav1/fleet/status",
    "/team/uav2/mission_state",
    "/team/uav2/status",
    "/team/uav2/watchdog/status",
    "/team/uav2/watchdog/tripped",
    "/team/uav2/fleet/status",
    "/team/fleet/progress",
)
DEVELOPMENT_IMAGE_TOPICS = tuple(
    "/team/qualification/uav{}/inference_image/compressed".format(index)
    for index in range(3)
)
DATASET_IMAGE_TOPICS = tuple(
    "/team/dataset/uav{}/image/compressed".format(index)
    for index in range(3)
)
TRUTH_TOPICS = ("/team/offline_eval/target_truth",)
OFFICIAL_SCORE_TOPICS = (
    "/standard_vtol_0/mavros/state",
    "/standard_vtol_1/mavros/state",
    "/standard_vtol_2/mavros/state",
    "/gazebo/model_states",
    "/xtdrone/standard_vtol_0/cmd",
    "/xtdrone/standard_vtol_1/cmd",
    "/xtdrone/standard_vtol_2/cmd",
    "/zhihang2026/static_targets/pose",
    "/zhihang2026/dynamic_targets/pose",
)
FORBIDDEN_TEAM_TOPICS = (
    "/gazebo/model_states",
    "/gazebo/set_model_states",
    "/team/offline_eval/target_truth",
)
OFFICIAL_START_ATTEMPTS = 3
OFFICIAL_START_TIMEOUT_SEC = 300.0
FLEET_START_RPC_TIMEOUT_SEC = 120.0
MISSION_STATUS_MAX_AGE_SEC = 2.0
MISSION_PREFLIGHT_STABLE_SEC = 4.0
PX4_SPEED_PROFILE = (
    ("MPC_XY_VEL_ALL", 18.0),
)
PX4_SPEED_READBACK_PROFILE = (
    ("MPC_XY_VEL_ALL", 18.0),
    ("MPC_XY_CRUISE", 18.0),
    ("MPC_XY_VEL_MAX", 18.0),
)
PX4_PARAM_RPC_TIMEOUT_SEC = 10.0
PX4_PARAM_PULL_TIMEOUT_SEC = 60.0
PX4_MIN_PARAMETER_COUNT = 500
PX4_PARAM_TOLERANCE = 0.01
OFFLINE_REPORT_SCHEMA_VERSION = 1
OFFLINE_ACCEPTANCE_CHECKS = frozenset(
    (
        "static_count",
        "static_median",
        "static_p90",
        "static_duplicates",
        "static_wrong_merge",
        "dynamic_switches",
        "dynamic_fragments",
        "dynamic_classes",
        "sync_valid_rate",
        "pose_gap_p95",
    )
)


class CampaignError(RuntimeError):
    pass


class OfficialEnvironmentState:
    """Conservative lifecycle state shared across bounded start attempts."""

    def __init__(self) -> None:
        self.environment_may_exist = False
        self.cleanup_uncertain = False
        self.started = False


class TriggerResponse:
    def __init__(self, success: bool, message: str) -> None:
        self.success = bool(success)
        self.message = str(message)


def _verify_ros_python_contract() -> None:
    """Fail before simulation startup when the team ROS overlay is absent."""

    required_modules = (
        "rospy",
        "mavros_msgs.msg",
        "zhihang_fleet_msgs.msg",
    )
    for module_name in required_modules:
        try:
            importlib.import_module(module_name)
        except (ImportError, ModuleNotFoundError) as exc:
            raise SystemExit(
                "P2 campaign ROS Python contract is unavailable ({}); run "
                "`source {}` before dry-run or flight"
                .format(
                    exc,
                    WORKSPACE / "devel/setup.bash",
                )
            )


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, payload: str) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(str(payload), encoding="utf-8")
    temporary.replace(path)


def _closed_evidence_manifest(report: Mapping[str, object]) -> Mapping[str, object]:
    """Create the immutable pre-evaluation manifest snapshot."""

    manifest = dict(report)
    manifest["schema_version"] = 2
    manifest["status"] = "EVIDENCE_CLOSED_PENDING_EVALUATION"
    manifest["passed"] = False
    manifest["verdict_source"] = "campaign_report.json"
    return manifest


def _truth_scene_fingerprint(truth_bag: Path) -> Mapping[str, object]:
    """Hash the first closed truth snapshot to identify the randomized layout."""

    import rosbag

    first = None
    with rosbag.Bag(str(truth_bag), "r") as bag:
        for _, message, _ in bag.read_messages(topics=[TRUTH_TOPICS[0]]):
            first = message
            break
    if first is None:
        raise CampaignError("truth bag contains no scene snapshot")
    rows = []
    for name, pose in sorted(zip(first.name, first.pose), key=lambda value: value[0]):
        rows.append({
            "name": str(name),
            "position": [
                round(float(pose.position.x), 6),
                round(float(pose.position.y), 6),
                round(float(pose.position.z), 6),
            ],
            "orientation": [
                round(float(pose.orientation.x), 6),
                round(float(pose.orientation.y), 6),
                round(float(pose.orientation.z), 6),
                round(float(pose.orientation.w), 6),
            ],
        })
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": 1,
        "algorithm": "sha256(first_offline_truth_snapshot_canonical_json)",
        "target_count": len(rows),
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "official_seed_control_available": False,
        "independence_rule": "holdout fingerprint must differ from every training run",
    }


def _validate_finite_duration_arguments(args: argparse.Namespace) -> None:
    """Reject every non-finite CLI time bound before any side effect."""

    duration_arguments = (
        ("--pilot-wall-sec", args.pilot_wall_sec),
        ("--expected-sim-sec", args.expected_sim_sec),
        ("--max-sim-sec", args.max_sim_sec),
        ("--max-wall-sec", args.max_wall_sec),
        ("--recovery-wall-sec", args.recovery_wall_sec),
        (
            "--dispatch-ready-stable-wall-sec",
            args.dispatch_ready_stable_wall_sec,
        ),
        ("--smoke-return-after-sim-sec", args.smoke_return_after_sim_sec),
    )
    for option, value in duration_arguments:
        if value is not None and not math.isfinite(float(value)):
            raise SystemExit("{} must be finite".format(option))


def _fleet_progress_is_successful_terminal(
    progress,
    *,
    mode: str,
    smoke_return_requested: bool,
) -> bool:
    """Fail closed on a latched fault before considering COMPLETE successful."""

    phase = str(progress.phase)
    if bool(progress.failure_latched):
        raise CampaignError(
            "fleet failure latched in {}: {}".format(phase, progress.reason)
        )
    if phase != "COMPLETE":
        return False
    if mode == SMOKE_CAMPAIGN_MODE and not smoke_return_requested:
        raise CampaignError(
            "fleet reached COMPLETE before all three fresh airborne proofs and "
            "the requested smoke return"
        )
    return True


def _validate_offline_evaluator_result(
    *,
    returncode: int,
    report_path: Path,
    expected_run_id: str,
    expected_evidence_sha256: Mapping[str, str],
) -> Mapping[str, object]:
    """Require a successful process and a self-consistent acceptance report."""

    if returncode != 0:
        raise CampaignError("offline evaluator exited {}".format(returncode))
    if not report_path.is_file() or report_path.is_symlink():
        raise CampaignError("offline evaluator did not produce a regular report.json")
    payload = _load_json_object(report_path)
    report_schema = payload.get("schema_version")
    if (
        type(report_schema) is not int
        or report_schema != OFFLINE_REPORT_SCHEMA_VERSION
    ):
        raise CampaignError(
            "offline report schema_version is not {}".format(
                OFFLINE_REPORT_SCHEMA_VERSION
            )
        )
    checks = payload.get("checks")
    if not isinstance(checks, Mapping):
        raise CampaignError("offline report checks is not an object")
    if set(checks) != OFFLINE_ACCEPTANCE_CHECKS:
        raise CampaignError("offline report checks do not match the required schema")
    if any(type(value) is not bool for value in checks.values()):
        raise CampaignError("offline report checks must contain only booleans")
    if not all(checks.values()):
        raise CampaignError("offline report contains a failed acceptance check")
    if payload.get("passed") is not True:
        raise CampaignError("offline report passed is not explicitly true")
    if not isinstance(expected_run_id, str) or not expected_run_id:
        raise CampaignError("expected campaign run_id is empty")
    if payload.get("manifest_run_id") != expected_run_id:
        raise CampaignError("offline report manifest_run_id differs from campaign")

    reported_hashes = payload.get("evidence_sha256")
    if not isinstance(reported_hashes, Mapping):
        raise CampaignError("offline report evidence_sha256 is not an object")
    expected_hashes = dict(expected_evidence_sha256)
    if set(reported_hashes) != set(expected_hashes):
        raise CampaignError("offline report evidence keys differ from campaign")
    for key, expected in expected_hashes.items():
        actual = reported_hashes.get(key)
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or not isinstance(actual, str)
            or actual.lower() != expected.lower()
        ):
            raise CampaignError(
                "offline report {} SHA256 differs from campaign".format(key)
            )
    return payload


def _command(
    args: Sequence[object],
    *,
    cwd: Path = WORKSPACE,
    timeout: float = 60.0,
    env: Optional[Mapping[str, str]] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        tuple(str(item) for item in args),
        cwd=str(cwd),
        env=None if env is None else dict(env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        raise CampaignError(
            "command failed ({}):\n{}".format(" ".join(map(str, args)), result.stdout)
        )
    return result


def _timeout_output(exc: subprocess.TimeoutExpired) -> str:
    chunks = []
    for value in (exc.stdout, exc.stderr):
        if isinstance(value, bytes):
            chunks.append(value.decode("utf-8", errors="replace"))
        elif isinstance(value, str):
            chunks.append(value)
    return "".join(chunks)


def _write_uncertain_environment_marker(campaign_dir: Path, reason: str) -> Path:
    marker = campaign_dir / "OFFICIAL_ENVIRONMENT_CLEANUP_UNCERTAIN.txt"
    marker.write_text(
        "Official environment cleanup could not be proven complete.\n"
        "Reason: {}\n"
        "Treat PX4/Gazebo processes as live until a later bounded deploy stop succeeds.\n"
        .format(reason),
        encoding="utf-8",
    )
    return marker


def _lingering_model_spawn_nodes() -> Tuple[str, ...]:
    """Find one-shot official spawn helpers that failed to exit.

    The official launch marks these helpers as required.  If one remains alive
    after all models are ready and later crashes, roslaunch shuts down Gazebo,
    all PX4 instances, and all MAVROS bridges.  Reject that cold start before
    any team controller is launched instead of accepting a latent failure.

    A wedged ``spawn_model`` can unregister its ROS node while its operating-
    system process remains alive, so both views are mandatory.
    """
    nodes = _command(("rosnode", "list"), cwd=WORKSPACE, timeout=10.0, check=False)
    if nodes.returncode != 0:
        raise CampaignError("could not audit official model spawn helpers")
    processes = _command(
        ("pgrep", "-af", r"/spawn_model .*standard_vtol_"),
        cwd=WORKSPACE,
        timeout=10.0,
        check=False,
    )
    if processes.returncode not in (0, 1):
        raise CampaignError("could not audit official model spawn processes")
    lingering = [
        "rosnode:{}".format(node.strip())
        for node in nodes.stdout.splitlines()
        if node.strip().endswith("_spawn") and "/standard_vtol_" in node
    ]
    lingering.extend(
        "process:{}".format(line.strip())
        for line in processes.stdout.splitlines()
        if line.strip()
    )
    return tuple(sorted(lingering))


def _start_official_environment(
    deploy: Path,
    campaign_dir: Path,
    *,
    headless: bool,
    environment: Mapping[str, str],
    attempts: List[Mapping[str, object]],
    lifecycle: OfficialEnvironmentState,
    record_score_bag: bool = False,
) -> None:
    """Perform three bounded cold starts and retain every attempt log."""

    command = (str(deploy), "competition" if record_score_bag else "start") + (
        ("--headless",) if headless else ()
    )
    failures = []
    for attempt in range(1, OFFICIAL_START_ATTEMPTS + 1):
        output = ""
        returncode: Optional[int] = None
        timed_out = False
        # A failed or timed-out deploy command can still have spawned a partial
        # PX4/Gazebo environment.  Set this *before* the first command so an
        # exception can never be misclassified as "nothing was started".
        lifecycle.environment_may_exist = True
        lifecycle.cleanup_uncertain = True
        try:
            result = _command(
                command,
                cwd=deploy.parent,
                timeout=OFFICIAL_START_TIMEOUT_SEC,
                env=environment,
                check=False,
            )
            output = result.stdout
            returncode = int(result.returncode)
        except subprocess.TimeoutExpired as exc:
            output = _timeout_output(exc)
            timed_out = True
        attempt_log = campaign_dir / "official_start_attempt_{:02d}.log".format(attempt)
        attempt_log.write_text(output, encoding="utf-8")
        row = {
            "attempt": attempt,
            "returncode": returncode,
            "timed_out": timed_out,
            "log": str(attempt_log),
        }
        attempts.append(row)
        if returncode == 0 and not timed_out:
            lingering = _lingering_model_spawn_nodes()
            row["lingering_model_spawn_nodes"] = list(lingering)
            if not lingering:
                (campaign_dir / "official_start.log").write_text(output, encoding="utf-8")
                lifecycle.started = True
                lifecycle.cleanup_uncertain = False
                return
            output += (
                "\n[FAIL] official one-shot model spawn helpers remained alive: {}\n"
                .format(", ".join(lingering))
            )
            attempt_log.write_text(output, encoding="utf-8")
            returncode = 125
            row["returncode"] = returncode

        reason = (
            "attempt {} timed out after {:.0f}s".format(
                attempt, OFFICIAL_START_TIMEOUT_SEC
            )
            if timed_out
            else "attempt {} exited {}".format(attempt, returncode)
        )
        failures.append("{}: {}".format(reason, output[-2000:]))

        # The deploy script normally cleans a failed startup itself.  An
        # explicit idempotent stop also covers a timeout before the script's
        # cleanup handler, so the next attempt is a genuine cold start.
        try:
            stopped = _command(
                (str(deploy), "stop"),
                cwd=deploy.parent,
                timeout=180.0,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            cleanup_log = campaign_dir / "official_failed_attempt_cleanup_{:02d}.log".format(
                attempt
            )
            cleanup_log.write_text(_timeout_output(exc), encoding="utf-8")
            lifecycle.cleanup_uncertain = True
            _write_uncertain_environment_marker(
                campaign_dir,
                "failed cold-start cleanup {} timed out".format(attempt),
            )
            raise CampaignError(
                "official cleanup timed out after failed cold start {}; refusing another attempt".format(
                    attempt
                )
            )
        cleanup_log = campaign_dir / "official_failed_attempt_cleanup_{:02d}.log".format(
            attempt
        )
        cleanup_log.write_text(stopped.stdout, encoding="utf-8")
        row["cleanup_returncode"] = int(stopped.returncode)
        row["cleanup_log"] = str(cleanup_log)
        if stopped.returncode != 0:
            lifecycle.cleanup_uncertain = True
            _write_uncertain_environment_marker(
                campaign_dir,
                "failed cold-start cleanup {} exited {}".format(
                    attempt, stopped.returncode
                ),
            )
            raise CampaignError(
                "official cleanup rejected after failed cold start {}; refusing another attempt".format(
                    attempt
                )
            )
        lifecycle.environment_may_exist = False
        lifecycle.cleanup_uncertain = False
        if attempt < OFFICIAL_START_ATTEMPTS:
            time.sleep(2.0)
    raise CampaignError(
        "official simulation failed three bounded cold starts\n" + "\n".join(failures)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_official_score_bag(path: Path) -> Mapping[str, object]:
    """Verify the manual-required score1 bag after it has been closed."""

    import rosbag

    if not path.is_file() or path.stat().st_size <= 0:
        raise CampaignError("closed official score1.bag is missing or empty")
    try:
        with rosbag.Bag(str(path), "r") as bag:
            topic_info = bag.get_type_and_topic_info().topics
            counts = {
                topic: int(topic_info[topic].message_count) if topic in topic_info else 0
                for topic in OFFICIAL_SCORE_TOPICS
            }
            start_sec = float(bag.get_start_time())
            end_sec = float(bag.get_end_time())
    except Exception as exc:
        raise CampaignError("official score1.bag is unreadable: {}".format(exc))
    missing = sorted(topic for topic, count in counts.items() if count <= 0)
    if missing:
        raise CampaignError(
            "official score1.bag has no messages for: {}".format(", ".join(missing))
        )
    for topic in (
        "/zhihang2026/static_targets/pose",
        "/zhihang2026/dynamic_targets/pose",
    ):
        if counts[topic] != 1:
            raise CampaignError(
                "{} must contain exactly one first-score message, found {}".format(
                    topic, counts[topic]
                )
            )
    if end_sec <= start_sec:
        raise CampaignError("official score1.bag has a non-positive time span")
    return {
        "path": str(path),
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": end_sec - start_sec,
        "topic_counts": counts,
        "passed": True,
    }


def _audit_fleet_separation(team_bag: Path) -> Mapping[str, object]:
    """Measure the same airborne separation bands enforced by the fleet core."""

    import rosbag

    minimum_any = None
    minimum_same_layer = None
    pair_samples = 0
    warning_samples = 0
    hold_samples = 0
    critical_samples = 0
    with rosbag.Bag(str(team_bag), "r") as bag:
        for _topic, message, _stamp in bag.read_messages(
            topics=["/team/fleet/progress"]
        ):
            airborne = [
                row for row in message.vehicles if row.armed and not row.landed
            ]
            for offset, first in enumerate(airborne):
                for second in airborne[offset + 1 :]:
                    pair_samples += 1
                    horizontal = math.hypot(
                        first.position_map.x - second.position_map.x,
                        first.position_map.y - second.position_map.y,
                    )
                    vertical = abs(first.position_map.z - second.position_map.z)
                    sample = {
                        "horizontal_m": horizontal,
                        "vertical_m": vertical,
                        "phase": str(message.phase),
                        "sim_time_sec": message.header.stamp.to_sec(),
                        "uav_pair": [int(first.uav_index), int(second.uav_index)],
                    }
                    if minimum_any is None or horizontal < minimum_any[0]:
                        minimum_any = (horizontal, sample)
                    if vertical < 3.0:
                        if (
                            minimum_same_layer is None
                            or horizontal < minimum_same_layer[0]
                        ):
                            minimum_same_layer = (horizontal, sample)
                        if horizontal < 50.0:
                            warning_samples += 1
                        if horizontal < 30.0:
                            hold_samples += 1
                        if horizontal < 15.0:
                            critical_samples += 1
    return {
        "airborne_pair_samples": pair_samples,
        "minimum_horizontal_any_altitude": (
            None if minimum_any is None else minimum_any[1]
        ),
        "minimum_horizontal_with_vertical_below_3m": (
            None if minimum_same_layer is None else minimum_same_layer[1]
        ),
        "warning_samples_horizontal_below_50m_vertical_below_3m": warning_samples,
        "hold_samples_horizontal_below_30m_vertical_below_3m": hold_samples,
        "critical_samples_horizontal_below_15m_vertical_below_3m": critical_samples,
        "passed_without_warning": warning_samples == 0,
    }


def _free_bytes(path: Path) -> int:
    stat = os.statvfs(str(path))
    return int(stat.f_bavail * stat.f_frsize)


def _wait(
    predicate,
    timeout_sec: float,
    description: str,
    processes: Sequence["ManagedProcess"] = (),
    interval_sec: float = 0.2,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return
        for process in processes:
            if not process.alive():
                raise CampaignError(
                    "{} exited while waiting for {}".format(process.name, description)
                )
        time.sleep(interval_sec)
    raise CampaignError("timed out waiting for {}".format(description))


class ManagedProcess:
    def __init__(
        self,
        name: str,
        command: Sequence[object],
        log_path: Path,
        *,
        cwd: Path = WORKSPACE,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.name = name
        self.log_path = log_path
        self.stream = log_path.open("wb")
        self.process = subprocess.Popen(
            tuple(str(item) for item in command),
            cwd=str(cwd),
            env=None if env is None else dict(env),
            stdout=self.stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def alive(self) -> bool:
        return self.process.poll() is None

    def stop(self, *, first_signal: int = signal.SIGINT) -> None:
        if self.alive():
            sequence = (
                (first_signal, 60.0 if first_signal == signal.SIGINT else 20.0),
                (signal.SIGTERM, 15.0),
                (signal.SIGKILL, 5.0),
            )
            for sig, timeout in sequence:
                if not self.alive():
                    break
                try:
                    os.killpg(self.process.pid, sig)
                    self.process.wait(timeout=timeout)
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    continue
            if self.alive():
                raise CampaignError("cannot stop owned process group {}".format(self.name))
        self.close_log()

    def close_log(self) -> None:
        if not self.stream.closed:
            self.stream.close()


class FleetMonitor:
    def __init__(self, rospy_module) -> None:
        from mavros_msgs.msg import ExtendedState, State
        from std_msgs.msg import String
        from zhihang_fleet_msgs.msg import FleetProgress

        self.rospy = rospy_module
        self.lock = threading.RLock()
        self.states: Dict[int, object] = {}
        self.state_at: Dict[int, float] = {}
        self.extended: Dict[int, object] = {}
        self.extended_at: Dict[int, float] = {}
        self.mission_status: Dict[int, Mapping[str, object]] = {}
        self.mission_status_at: Dict[int, float] = {}
        self.progress = None
        self.progress_at = float("-inf")
        self.phase_history: List[Mapping[str, object]] = []
        self.subscribers = []
        for index in range(3):
            self.subscribers.append(
                rospy_module.Subscriber(
                    "/standard_vtol_{}/mavros/state".format(index),
                    State,
                    self._state_cb,
                    callback_args=index,
                    queue_size=1,
                )
            )
            self.subscribers.append(
                rospy_module.Subscriber(
                    "/team/uav{}/status".format(index),
                    String,
                    self._mission_status_cb,
                    callback_args=index,
                    queue_size=1,
                )
            )
            self.subscribers.append(
                rospy_module.Subscriber(
                    "/standard_vtol_{}/mavros/extended_state".format(index),
                    ExtendedState,
                    self._extended_cb,
                    callback_args=index,
                    queue_size=1,
                )
            )
        self.subscribers.append(
            rospy_module.Subscriber(
                "/team/fleet/progress",
                FleetProgress,
                self._progress_cb,
                queue_size=1,
            )
        )

    def _state_cb(self, message, index: int) -> None:
        with self.lock:
            self.states[index] = message
            self.state_at[index] = time.monotonic()

    def _extended_cb(self, message, index: int) -> None:
        with self.lock:
            self.extended[index] = message
            self.extended_at[index] = time.monotonic()

    def _mission_status_cb(self, message, index: int) -> None:
        now = time.monotonic()
        try:
            payload = json.loads(str(message.data))
        except (TypeError, ValueError):
            payload = None
        with self.lock:
            if isinstance(payload, Mapping):
                self.mission_status[index] = dict(payload)
            else:
                self.mission_status.pop(index, None)
            self.mission_status_at[index] = now

    def _progress_cb(self, message) -> None:
        now = time.monotonic()
        with self.lock:
            self.progress = message
            self.progress_at = now
            phase = str(message.phase)
            if not self.phase_history or self.phase_history[-1]["phase"] != phase:
                self.phase_history.append(
                    {
                        "phase": phase,
                        "wall_time": time.time(),
                        "sim_time": self.rospy.Time.now().to_sec(),
                        "failure_latched": bool(message.failure_latched),
                        "reason": str(message.reason),
                    }
                )

    def evidence(self) -> Tuple[VehicleEvidence, ...]:
        now = time.monotonic()
        with self.lock:
            rows = []
            for index in range(3):
                state = self.states.get(index)
                extended = self.extended.get(index)
                rows.append(
                    VehicleEvidence(
                        index,
                        bool(state is not None and state.connected),
                        bool(state is not None and state.armed),
                        int(0 if extended is None else extended.landed_state),
                        now - self.state_at.get(index, float("-inf")),
                        now - self.extended_at.get(index, float("-inf")),
                    )
                )
            return tuple(rows)

    def cleanup_safe(self, *, require_terminal: bool = False) -> bool:
        if not fleet_cleanup_safe(self.evidence()):
            return False
        if not require_terminal:
            return True
        now = time.monotonic()
        with self.lock:
            if self.progress is None or now - self.progress_at > 1.0:
                return False
            phase = str(self.progress.phase)
            rows = []
            for index in range(3):
                payload = self.mission_status.get(index, {})
                rows.append(
                    MissionCleanupEvidence(
                        uav_index=index,
                        mission_state=str(payload.get("state", "UNKNOWN")),
                        arm_transaction_pending=payload.get(
                            "arm_transaction_pending", True
                        ),
                        arm_request_published=payload.get(
                            "arm_request_published", True
                        ),
                        age_sec=now
                        - self.mission_status_at.get(index, float("-inf")),
                    )
                )
        return fleet_adapter_cleanup_safe(rows, phase)

    def mission_dispatch_evidence(self) -> Tuple[MissionDispatchEvidence, ...]:
        now = time.monotonic()
        with self.lock:
            rows = []
            for index in range(3):
                payload = self.mission_status.get(index, {})
                rows.append(
                    MissionDispatchEvidence(
                        uav_index=index,
                        mission_state=payload.get("state"),
                        preflight_ready=payload.get("preflight_ready"),
                        preflight_stable_sec=payload.get("preflight_stable_sec"),
                        arm_transaction_pending=payload.get(
                            "arm_transaction_pending"
                        ),
                        age_sec=now
                        - self.mission_status_at.get(index, float("-inf")),
                    )
                )
            return tuple(rows)

    def ready(self) -> bool:
        with self.lock:
            progress_ready = bool(
                self.progress is not None
                and time.monotonic() - self.progress_at <= 3.0
                and ready_progress(self.progress)
                and str(self.progress.plan_id) == PLAN_ID
                and str(self.progress.plan_hash) == PLAN_HASH
            )
        return bool(
            progress_ready
            and mission_dispatch_ready(
                self.mission_dispatch_evidence(),
                min_preflight_stable_sec=MISSION_PREFLIGHT_STABLE_SEC,
                max_age_sec=MISSION_STATUS_MAX_AGE_SEC,
            )
        )

    def snapshot(self):
        with self.lock:
            return self.progress, time.monotonic() - self.progress_at


def _start_team_stack(
        campaign_dir: Path, model_path: Path,
        record_inference_images: bool = False,
        record_dataset_images: bool = False,
        flight_only: bool = False,
        perception_backend: str = "local",
        remote_server_url: str = "",
        remote_runtime_config: str = "",
        remote_model_name: str = FINAL_REMOTE_MODEL_NAME,
        remote_model_sha256: str = FINAL_REMOTE_MODEL_SHA256,
        require_clean_git_for_control: bool = True,
        enable_official_publish: bool = False) -> ManagedProcess:
    command: List[object] = [
        "roslaunch",
        "zhihang_single_uav",
        "three_uav_system.launch",
        "model_path:={}".format(model_path),
        "profile_config:={}".format(
            WORKSPACE / "src/zhihang_single_uav/config/single_uav_competition_overrides.yaml"
        ),
        "fleet_authorization:={}".format(FLEET_TOKEN),
        "enable_control:=true",
        "allow_arm:=true",
        "require_clean_git_for_control:={}".format(
            "true" if require_clean_git_for_control else "false"
        ),
        "enable_watchdog:=true",
        "enable_fleet_interface:=true",
        "enable_perception:={}".format("false" if flight_only else "true"),
        # Dataset collection keeps perception running and records its outputs,
        # but camera evidence must not be discarded because a remote detector
        # has a transient liveness fault. Physical flight safeguards remain on.
        "require_pipeline_health:={}".format(
            "false" if (record_dataset_images or flight_only) else "true"),
        "perception_backend:={}".format(perception_backend),
        "remote_server_url:={}".format(remote_server_url),
        "remote_runtime_config:={}".format(remote_runtime_config),
        "remote_model_name:={}".format(remote_model_name),
        "remote_model_sha256:={}".format(remote_model_sha256),
        "expected_detection_model_sha256:={}".format(
            remote_model_sha256
            if perception_backend == "remote"
            else EXPECTED_MODEL_SHA256
        ),
        "enable_score_adapter:={}".format("false" if flight_only else "true"),
        "publish_debug_image:={}".format(
            "true" if record_inference_images else "false"),
        "debug_authorization:={}".format(
            "RECORD_DEVELOPMENT_ONLY" if record_inference_images else ""),
        "record_dataset_images:={}".format(
            "true" if record_dataset_images else "false"),
        "dataset_authorization:={}".format(
            "RECORD_DATASET_DEVELOPMENT_ONLY" if record_dataset_images else ""),
        "dataset_image_hz:=5.0",
        "dataset_jpeg_quality:=85",
        "enable_official_score_publish:={}".format(
            "true" if enable_official_publish else "false"),
        "official_score_authorization:={}".format(
            "PUBLISH_OFFICIAL_SCORE_ONCE" if enable_official_publish else ""),
        "official_score_latch_path:={}".format(
            WORKSPACE / "output/score_latches" / "{}.latch".format(campaign_dir.name)
            if enable_official_publish else ""),
    ]
    for index in range(3):
        command.extend(
            (
                "control_authorization_uav{}:={}".format(index, CONTROL_TOKENS[index]),
                "watchdog_authorization_uav{}:={}".format(index, WATCHDOG_TOKENS[index]),
                "fleet_adapter_authorization_uav{}:={}".format(index, ADAPTER_TOKENS[index]),
            )
        )
    environment = os.environ.copy()
    ros_home = campaign_dir / "ros_home"
    ros_home.mkdir(parents=True, exist_ok=False)
    environment["ROS_HOME"] = str(ros_home)
    environment["ROS_LOG_DIR"] = str(ros_home / "log")
    return ManagedProcess(
        "three_uav_team_stack",
        command,
        campaign_dir / "team_stack.log",
        env=environment,
    )


def _verify_remote_backend(
        server_url: str,
        model_name: str = FINAL_REMOTE_MODEL_NAME,
        model_sha256: str = FINAL_REMOTE_MODEL_SHA256) -> Mapping[str, object]:
    """Fail before simulator startup unless the audited CUDA service is ready."""

    module = importlib.import_module(
        "zhihang_perception_runtime.remote_inference"
    )
    if (
        model_name == "yolo26n_best_fp32_960.onnx"
        and model_sha256 == EXPECTED_MODEL_SHA256
    ):
        client = module.RemoteInferenceClient(server_url, timeout_sec=0.30)
    else:
        from zhihang_perception_runtime.model_contract import audited_model_contract
        contract = audited_model_contract(model_name, model_sha256)
        client = module.RemoteInferenceClient(
            server_url, timeout_sec=0.30, contract=contract)
    health = client.health()
    if not health.ready:
        raise SystemExit("upper-host inference service reports not ready")
    if health.provider != "CUDAExecutionProvider":
        raise SystemExit(
            "upper-host inference is not using the NVIDIA GPU: {}".format(
                health.provider
            )
        )
    return {
        "ready": bool(health.ready),
        "provider": str(health.provider),
        "model_name": str(health.model_name),
        "model_sha256": str(health.model_sha256),
        "server_url": str(server_url),
    }


def _start_truth_sampler(campaign_dir: Path) -> ManagedProcess:
    return ManagedProcess(
        "offline_truth_sampler",
        (
            sys.executable,
            str(WORKSPACE / "tools/offline_eval/truth_sampler_node.py"),
            "_offline_truth_authorization:={}".format(TRUTH_TOKEN),
            "_publish_rate_hz:=10.0",
        ),
        campaign_dir / "truth_sampler.log",
    )


def _start_bag(name: str, path: Path, topics: Sequence[str], log: Path) -> ManagedProcess:
    return ManagedProcess(
        name,
        ("rosbag", "record", "--lz4", "-O", str(path)) + tuple(topics),
        log,
    )


def _wait_for_live_official_scores(timeout_sec: float = 30.0) -> Mapping[str, object]:
    """Prove both latched first-score messages exist before closing rosbag."""

    observed = {}
    for topic in (
        "/zhihang2026/static_targets/pose",
        "/zhihang2026/dynamic_targets/pose",
    ):
        try:
            result = _command(
                ("rostopic", "echo", "-n", "1", topic),
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise CampaignError(
                "timed out waiting for the first official score message on {}".format(
                    topic
                )
            )
        if result.returncode != 0 or "header_timestamp:" not in result.stdout:
            raise CampaignError(
                "official score message was unavailable on {}: {}".format(
                    topic, result.stdout.strip()
                )
            )
        observed[topic] = True
    # Give the already-running score1 recorder a scheduling interval to commit
    # both messages before cleanup sends it SIGINT.
    time.sleep(1.0)
    return {"passed": True, "topics": observed}


def _active_bag_size(path: Path) -> int:
    active = path.with_suffix(path.suffix + ".active")
    if active.is_file():
        return active.stat().st_size
    return path.stat().st_size if path.is_file() else 0


def _call_trigger(name: str, *, timeout: float = 15.0) -> TriggerResponse:
    """Call a Trigger service in a killable subprocess with a wall bound.

    ``rospy.wait_for_service(timeout=...)`` only bounds discovery; the ensuing
    in-process RPC can block forever.  The CLI subprocess covers discovery and
    the RPC itself, and ``subprocess.run`` kills it on timeout.
    """

    try:
        result = _command(
            ("rosservice", "call", name), timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise CampaignError(
            "Trigger RPC {} exceeded its {:.1f}s wall bound: {}".format(
                name, timeout, _timeout_output(exc).strip()
            )
        )
    if result.returncode != 0:
        raise CampaignError(
            "Trigger RPC {} exited {}: {}".format(
                name, result.returncode, result.stdout.strip()
            )
        )
    try:
        import yaml

        payload = yaml.safe_load(result.stdout)
    except Exception as exc:
        raise CampaignError("Trigger RPC {} returned invalid YAML: {}".format(name, exc))
    if not isinstance(payload, Mapping) or type(payload.get("success")) is not bool:
        raise CampaignError(
            "Trigger RPC {} returned no explicit boolean success field".format(name)
        )
    message = payload.get("message", "")
    if not isinstance(message, str):
        raise CampaignError(
            "Trigger RPC {} returned a non-string message field".format(name)
        )
    return TriggerResponse(bool(payload["success"]), message)


def _decode_px4_parameter_response(
    result: subprocess.CompletedProcess,
    *,
    service: str,
    parameter: str,
    expected: float,
) -> float:
    """Require an explicit successful MAVROS parameter reply at the target value."""

    if result.returncode != 0:
        raise CampaignError(
            "PX4 parameter RPC {} exited {}: {}".format(
                service, result.returncode, result.stdout.strip()
            )
        )
    try:
        import yaml

        payload = yaml.safe_load(result.stdout)
    except Exception as exc:
        raise CampaignError(
            "PX4 parameter RPC {} returned invalid YAML: {}".format(service, exc)
        )
    if not isinstance(payload, Mapping) or type(payload.get("success")) is not bool:
        raise CampaignError(
            "PX4 parameter RPC {} returned no explicit boolean success".format(service)
        )
    if not payload["success"]:
        raise CampaignError(
            "PX4 rejected parameter {} through {}".format(parameter, service)
        )
    value = payload.get("value")
    if not isinstance(value, Mapping):
        raise CampaignError(
            "PX4 parameter RPC {} returned no value object".format(service)
        )
    actual = value.get("real")
    if not isinstance(actual, (int, float)) or isinstance(actual, bool):
        raise CampaignError(
            "PX4 parameter {} returned no numeric real value".format(parameter)
        )
    actual = float(actual)
    if not math.isfinite(actual) or abs(actual - expected) > PX4_PARAM_TOLERANCE:
        raise CampaignError(
            "PX4 parameter {} is {:.6g}, expected {:.6g}".format(
                parameter, actual, expected
            )
        )
    return actual


def _call_px4_parameter(
    *,
    service: str,
    request: str,
    parameter: str,
    expected: float,
) -> float:
    try:
        result = _command(
            ("rosservice", "call", service, request),
            timeout=PX4_PARAM_RPC_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CampaignError(
            "PX4 parameter RPC {} exceeded its {:.1f}s wall bound: {}".format(
                service, PX4_PARAM_RPC_TIMEOUT_SEC, _timeout_output(exc).strip()
            )
        )
    return _decode_px4_parameter_response(
        result,
        service=service,
        parameter=parameter,
        expected=expected,
    )


def _pull_px4_parameters(uav_index: int) -> Mapping[str, object]:
    """Populate MAVROS' parameter cache before attempting named writes."""

    service = "/standard_vtol_{}/mavros/param/pull".format(uav_index)
    try:
        result = _command(
            ("rosservice", "call", service, "force_pull: true"),
            timeout=PX4_PARAM_PULL_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CampaignError(
            "PX4 parameter pull {} exceeded its {:.1f}s wall bound: {}".format(
                service, PX4_PARAM_PULL_TIMEOUT_SEC, _timeout_output(exc).strip()
            )
        )
    if result.returncode != 0:
        raise CampaignError(
            "PX4 parameter pull {} exited {}: {}".format(
                service, result.returncode, result.stdout.strip()
            )
        )
    try:
        import yaml

        payload = yaml.safe_load(result.stdout)
    except Exception as exc:
        raise CampaignError(
            "PX4 parameter pull {} returned invalid YAML: {}".format(service, exc)
        )
    if not isinstance(payload, Mapping) or type(payload.get("success")) is not bool:
        raise CampaignError(
            "PX4 parameter pull {} returned no explicit boolean success".format(
                service
            )
        )
    received = payload.get("param_received")
    if (
        not payload["success"]
        or not isinstance(received, int)
        or isinstance(received, bool)
        or received < PX4_MIN_PARAMETER_COUNT
    ):
        raise CampaignError(
            "PX4 parameter pull for uav{} was incomplete: success={} count={}".format(
                uav_index, payload["success"], received
            )
        )
    return {
        "uav_index": uav_index,
        "success": True,
        "parameter_count": received,
    }


def _configure_px4_speed_profile(campaign_dir: Path) -> Mapping[str, object]:
    """Set and independently read back every volatile PX4 speed parameter."""

    pulls = [_pull_px4_parameters(uav_index) for uav_index in range(3)]
    writes: List[Mapping[str, object]] = []
    readbacks: List[Mapping[str, object]] = []
    for uav_index in range(3):
        namespace = "/standard_vtol_{}/mavros/param".format(uav_index)
        for parameter, target in PX4_SPEED_PROFILE:
            set_service = namespace + "/set"
            set_request = (
                "param_id: '{}'\nvalue: {{integer: 0, real: {:.6f}}}".format(
                    parameter, target
                )
            )
            set_value = _call_px4_parameter(
                service=set_service,
                request=set_request,
                parameter=parameter,
                expected=target,
            )
            writes.append(
                {
                    "uav_index": uav_index,
                    "parameter": parameter,
                    "target": target,
                    "set_reply": set_value,
                    "volatile_runtime_only": True,
                }
            )
        for parameter, target in PX4_SPEED_READBACK_PROFILE:
            get_service = namespace + "/get"
            deadline = time.monotonic() + PX4_PARAM_RPC_TIMEOUT_SEC
            last_error: Optional[Exception] = None
            while time.monotonic() < deadline:
                try:
                    get_value = _call_px4_parameter(
                        service=get_service,
                        request="param_id: '{}'".format(parameter),
                        parameter=parameter,
                        expected=target,
                    )
                    break
                except CampaignError as exc:
                    last_error = exc
                    time.sleep(0.2)
            else:
                raise CampaignError(
                    "PX4 derived speed parameter {} did not settle for uav{}: {}".format(
                        parameter, uav_index, last_error
                    )
                )
            readbacks.append(
                {
                    "uav_index": uav_index,
                    "parameter": parameter,
                    "target": target,
                    "readback": get_value,
                }
            )
    result = {
        "parameter_pulls": pulls,
        "writes": writes,
        "readbacks": readbacks,
        "verified": True,
    }
    _atomic_json(campaign_dir / "px4_speed_profile.json", result)
    return result


def _monitor_possible_airborne(monitor: Optional[FleetMonitor]) -> bool:
    if monitor is None:
        return False
    try:
        return any(
            row.armed or row.landed_state in (2, 3, 4)
            for row in monitor.evidence()
        )
    except Exception:
        # A start transaction plus an unreadable monitor is handled by the
        # explicit ``fleet_start_attempted`` branch.  Before a start attempt,
        # an unreadable monitor alone is not authority to send fleet commands.
        return False


def _safety_return_required(
    *,
    fleet_start_attempted: bool,
    fleet_start_explicitly_rejected: bool,
    monitor: Optional[FleetMonitor],
) -> bool:
    # A negative Trigger response is not a transport-level rollback proof: the
    # service may have staged/committed a plan or crossed the release boundary
    # before reporting a later failure.  Every attempted start therefore gets
    # an idempotent best-effort RETURN unless fresh ground proof already exists.
    return bool(
        fleet_start_attempted or _monitor_possible_airborne(monitor)
    )


def _safety_first_evidence_shutdown(
    campaign_dir: Path,
    *,
    return_required: bool,
    reason: str,
    recorders: Sequence[Optional[ManagedProcess]],
    truth: Optional[ManagedProcess],
) -> Mapping[str, object]:
    """Attempt bounded RETURN before stopping any evidence producer.

    This helper deliberately absorbs cleanup errors so the caller can continue
    recovery and preserve the live flight-control stack when ground proof is
    unavailable.
    """

    events: List[Mapping[str, object]] = []
    errors = []
    return_row: Mapping[str, object] = {
        "required": bool(return_required),
        "attempted": False,
        "accepted": False,
        "reason": reason,
    }
    if return_required:
        started_at = time.time()
        row: Dict[str, object] = dict(return_row)
        row.update({"attempted": True, "started_wall_time": started_at})
        events.append({"event": "return_home_attempt", "wall_time": started_at})
        try:
            response = _call_trigger("/team/fleet/return_home", timeout=10.0)
            row.update(
                {
                    "accepted": bool(response.success),
                    "message": str(response.message),
                }
            )
            if not response.success:
                errors.append(
                    "safety RETURN was explicitly rejected: {}".format(response.message)
                )
        except Exception as exc:
            row["error"] = "{}: {}".format(type(exc).__name__, exc)
            errors.append("bounded safety RETURN failed: {}".format(exc))
        row["completed_wall_time"] = time.time()
        return_row = row

    for recorder in recorders:
        if recorder is None:
            continue
        events.append(
            {"event": "stop_{}".format(recorder.name), "wall_time": time.time()}
        )
        try:
            recorder.stop()
        except Exception as exc:
            errors.append("{} cleanup failed: {}".format(recorder.name, exc))
    if truth is not None:
        events.append({"event": "stop_{}".format(truth.name), "wall_time": time.time()})
        try:
            truth.stop()
        except Exception as exc:
            errors.append("truth sampler cleanup failed: {}".format(exc))

    payload = {
        "return_home": dict(return_row),
        "events": events,
        "errors": errors,
    }
    _atomic_json(campaign_dir / "safety_first_shutdown.json", payload)
    return payload


def _wait_continuous_ground(
    monitor: FleetMonitor,
    timeout_sec: float,
    *,
    require_terminal: bool,
    stable_sec: float = 3.0,
) -> bool:
    deadline = time.monotonic() + timeout_sec
    stable_since = None
    while time.monotonic() < deadline:
        if monitor.cleanup_safe(require_terminal=require_terminal):
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= stable_sec:
                return True
        else:
            stable_since = None
        time.sleep(0.25)
    return False


def _wait_continuous_ready(
    monitor: FleetMonitor,
    timeout_sec: float,
    *,
    stable_sec: float,
    processes: Sequence[ManagedProcess],
) -> Mapping[str, object]:
    """Prove an uninterrupted fresh fleet-health interval before dispatch."""

    gate = StableReadinessGate(stable_sec)
    deadline = time.monotonic() + timeout_sec
    observations = 0
    resets = 0
    was_stable = False
    started_at = time.time()
    while time.monotonic() < deadline:
        for process in processes:
            if not process.alive():
                raise CampaignError(
                    "{} exited during the continuous dispatch-health gate".format(
                        process.name
                    )
                )
        ready = monitor.ready()
        observations += 1
        if not ready and gate.stable_since is not None:
            resets += 1
        was_stable = gate.observe(ready, time.monotonic())
        if was_stable:
            return {
                "passed": True,
                "required_wall_sec": stable_sec,
                "mission_status_max_age_sec": MISSION_STATUS_MAX_AGE_SEC,
                "mission_preflight_stable_sec": MISSION_PREFLIGHT_STABLE_SEC,
                "observed_wall_sec": gate.observed_duration_sec,
                "observations": observations,
                "resets": resets,
                "started_wall_time": started_at,
                "completed_wall_time": time.time(),
            }
        time.sleep(0.2)
    raise CampaignError(
        "fleet readiness did not remain continuously healthy for {:.1f}s before dispatch"
        .format(stable_sec)
    )


def _flight_artifact_dirs(started_wall: float) -> List[Path]:
    root = WORKSPACE / "output/flight_qualification"
    if not root.is_dir():
        return []
    result = []
    for path in sorted(root.iterdir()):
        if not path.is_dir():
            continue
        manifest = path / "run_manifest.json"
        summary = path / "mission_summary.json"
        timestamps = [
            candidate.stat().st_mtime
            for candidate in (manifest, summary)
            if candidate.is_file()
        ]
        if timestamps and max(timestamps) >= started_wall - 2.0:
            result.append(path)
    return result


def _load_json_object(path: Path) -> Mapping[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CampaignError("cannot decode {}: {}".format(path, exc))
    if not isinstance(value, dict):
        raise CampaignError("{} does not contain a JSON object".format(path))
    return value


def _flight_run_inventory(started_wall: float) -> List[Mapping[str, object]]:
    """List artifact pairs for audit without claiming qualification."""

    result = []
    for path in _flight_artifact_dirs(started_wall):
        manifest = path / "run_manifest.json"
        summary = path / "mission_summary.json"
        result.append(
            {
                "path": str(path),
                "manifest_present": manifest.is_file(),
                "summary_present": summary.is_file(),
                "manifest_sha256": _sha256(manifest) if manifest.is_file() else "",
                "summary_sha256": _sha256(summary) if summary.is_file() else "",
            }
        )
    return result


def _qualify_full_flight_runs(
    started_wall: float,
    campaign_dir: Path,
    *,
    expected_git_commit: str,
    expected_sim_run_id: str,
) -> Mapping[str, object]:
    """Run all three single-UAV analyzers, then validate cross-run identity."""

    decoded_runs = []
    evidence_rows = []
    paths = _flight_artifact_dirs(started_wall)
    for ordinal, path in enumerate(paths, 1):
        manifest_path = path / "run_manifest.json"
        summary_path = path / "mission_summary.json"
        manifest: Mapping[str, object] = {}
        summary: Mapping[str, object] = {}
        analyzer_payload: Mapping[str, object] = {}
        analyzer_returncode = -1
        load_error = ""
        try:
            if not manifest_path.is_file() or not summary_path.is_file():
                raise CampaignError(
                    "{} must contain exactly one run_manifest.json and mission_summary.json"
                    .format(path)
                )
            manifest = _load_json_object(manifest_path)
            summary = _load_json_object(summary_path)
            verdict = _command(
                (
                    sys.executable,
                    WORKSPACE
                    / "src/zhihang_single_uav/scripts/analyze_flight_qualification.py",
                    path,
                ),
                timeout=60.0,
                check=False,
            )
            analyzer_returncode = int(verdict.returncode)
            analyzer_log = campaign_dir / "uav_analyzer_{:02d}.json".format(ordinal)
            analyzer_log.write_text(verdict.stdout, encoding="utf-8")
            analyzer_payload = json.loads(verdict.stdout)
            if not isinstance(analyzer_payload, dict):
                analyzer_payload = {
                    "passed": False,
                    "failures": ["analyzer output is not a JSON object"],
                }
            if analyzer_returncode != 0:
                analyzer_payload = dict(analyzer_payload)
                analyzer_payload["passed"] = False
        except Exception as exc:
            load_error = "{}: {}".format(type(exc).__name__, exc)
            analyzer_payload = {"passed": False, "failures": [load_error]}

        decoded_runs.append(
            {
                "path": str(path),
                "manifest": manifest,
                "summary": summary,
                "analyzer": analyzer_payload,
            }
        )
        evidence_rows.append(
            {
                "path": str(path),
                "manifest_present": manifest_path.is_file(),
                "summary_present": summary_path.is_file(),
                "manifest_sha256": (
                    _sha256(manifest_path) if manifest_path.is_file() else ""
                ),
                "summary_sha256": (
                    _sha256(summary_path) if summary_path.is_file() else ""
                ),
                "analyzer_returncode": analyzer_returncode,
                "analyzer_passed": analyzer_payload.get("passed") is True,
                "error": load_error,
            }
        )

    validation = validate_full_flight_artifacts(
        decoded_runs,
        expected_git_commit=expected_git_commit,
        expected_sim_run_id=expected_sim_run_id,
        expected_plan_id=PLAN_ID,
        expected_plan_hash=PLAN_HASH,
    )
    return {
        "accepted": validation["accepted"],
        "failures": list(validation["failures"]),
        "vehicles": list(validation["vehicles"]),
        "artifacts": evidence_rows,
    }


def _verify_team_topic_boundary(team_topics=TEAM_TOPICS) -> None:
    overlap = sorted(set(team_topics).intersection(FORBIDDEN_TEAM_TOPICS))
    if overlap:
        raise CampaignError("truth topic leaked into TEAM_TOPICS: {}".format(overlap))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pilot-wall-sec", type=float, default=60.0)
    parser.add_argument("--expected-sim-sec", type=float, default=2100.0)
    parser.add_argument("--max-sim-sec", type=float, default=2400.0)
    parser.add_argument("--max-wall-sec", type=float, default=43200.0)
    parser.add_argument("--recovery-wall-sec", type=float, default=1800.0)
    parser.add_argument(
        "--record-inference-images",
        action="store_true",
        help=(
            "record JPEG inference frames for development diagnosis; allowed "
            "only in smoke or dataset-collection mode"
        ),
    )
    parser.add_argument(
        "--dataset-collection",
        action="store_true",
        help=(
            "run all coverage lanes with development images and closed truth "
            "evidence; permanently non-qualifying and guarded by a 16 GiB reserve"
        ),
    )
    parser.add_argument(
        "--collection-label",
        default="",
        help="auditable purpose such as suv_train_01 or independent_holdout_01",
    )
    parser.add_argument(
        "--flight-only",
        action="store_true",
        help=(
            "qualify three-UAV coverage, separation, return and landing "
            "without perception or scoring"
        ),
    )
    parser.add_argument(
        "--perception-backend",
        choices=("local", "remote"),
        default="remote",
        help="run detection on this VM (local) or the upper-host GPU (remote)",
    )
    parser.add_argument(
        "--remote-server-url",
        default=os.environ.get(
            "ZH_REMOTE_INFERENCE_URL", "http://192.168.52.1:8765"
        ),
    )
    parser.add_argument(
        "--remote-model-name",
        default=os.environ.get(
            "ZH_REMOTE_MODEL_NAME", FINAL_REMOTE_MODEL_NAME
        ),
    )
    parser.add_argument(
        "--remote-runtime-config",
        default=str(
            WORKSPACE
            / "src/zhihang_perception_runtime/config/remote_three_uav_active.yaml"
        ),
    )
    parser.add_argument(
        "--remote-model-sha256",
        default=os.environ.get("ZH_REMOTE_MODEL_SHA256", FINAL_REMOTE_MODEL_SHA256),
    )
    parser.add_argument(
        "--development-dirty-smoke",
        action="store_true",
        help=(
            "allow a dirty worktree only for a permanently non-qualifying "
            "short smoke flight"
        ),
    )
    parser.add_argument(
        "--dispatch-ready-stable-wall-sec",
        type=float,
        default=5.0,
        help="continuous fresh fleet-health interval required immediately before dispatch",
    )
    parser.add_argument(
        "--smoke-return-after-sim-sec",
        type=float,
        default=None,
        help=(
            "run a deliberately non-qualifying P2 smoke flight and command fleet "
            "return this many simulation seconds after fresh airborne proof has "
            "been observed for uav0, uav1, and uav2"
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=FINAL_REMOTE_MODEL_PATH,
    )
    args = parser.parse_args()
    _validate_finite_duration_arguments(args)
    try:
        mode = (
            DATASET_COLLECTION_MODE
            if args.dataset_collection
            else campaign_mode(args.smoke_return_after_sim_sec)
        )
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not 10.0 <= args.pilot_wall_sec <= 300.0:
        raise SystemExit("--pilot-wall-sec must be in [10, 300]")
    if args.flight_only and args.record_inference_images:
        raise SystemExit("--flight-only cannot record inference images")
    if args.flight_only and args.dataset_collection:
        raise SystemExit("--flight-only cannot be combined with --dataset-collection")
    if args.flight_only and args.perception_backend != "local":
        raise SystemExit("--flight-only does not use a perception backend")
    if min(args.expected_sim_sec, args.max_sim_sec, args.max_wall_sec, args.recovery_wall_sec) <= 0.0:
        raise SystemExit("all duration bounds must be positive")
    if mode in (FULL_CAMPAIGN_MODE, DATASET_COLLECTION_MODE) and args.max_sim_sec < args.expected_sim_sec:
        raise SystemExit("--max-sim-sec must be >= --expected-sim-sec")
    if not 2.0 <= args.dispatch_ready_stable_wall_sec <= 60.0:
        raise SystemExit("--dispatch-ready-stable-wall-sec must be in [2, 60]")
    if (
        args.smoke_return_after_sim_sec is not None
        and args.smoke_return_after_sim_sec >= args.max_sim_sec
    ):
        raise SystemExit("--smoke-return-after-sim-sec must be below --max-sim-sec")
    if args.record_inference_images and mode not in (SMOKE_CAMPAIGN_MODE, DATASET_COLLECTION_MODE):
        raise SystemExit(
            "--record-inference-images requires smoke or dataset-collection mode"
        )
    if args.dataset_collection:
        if args.smoke_return_after_sim_sec is not None:
            raise SystemExit("--dataset-collection cannot use smoke return")
        if not str(args.collection_label).strip():
            raise SystemExit("--dataset-collection requires --collection-label")
    elif args.collection_label:
        raise SystemExit("--collection-label requires --dataset-collection")
    if args.development_dirty_smoke and mode != SMOKE_CAMPAIGN_MODE:
        raise SystemExit(
            "--development-dirty-smoke requires --smoke-return-after-sim-sec"
        )
    record_inference_images = bool(
        args.record_inference_images or args.dataset_collection
    )
    # Raw development images are intentionally more complete than inference
    # debug frames.  They are allowed only in non-qualification collection.
    record_dataset_images = bool(args.dataset_collection)
    team_topics = TEAM_TOPICS + (
        DEVELOPMENT_IMAGE_TOPICS if record_inference_images else ())
    team_topics = team_topics + (
        DATASET_IMAGE_TOPICS if record_dataset_images else ())
    forecast_sim_sec = args.expected_sim_sec
    if mode == SMOKE_CAMPAIGN_MODE:
        # Include a conservative ten-minute simulated recovery allowance,
        # while avoiding a false full-route storage claim for a short smoke.
        forecast_sim_sec = min(
            args.expected_sim_sec,
            float(args.smoke_return_after_sim_sec) + 600.0,
        )

    # This import-only check has no ROS-master dependency and therefore must
    # run before any official process is started.  It prevents an unsourced
    # team overlay from consuming a full simulator startup just to fail while
    # constructing FleetMonitor.
    _verify_ros_python_contract()
    _verify_team_topic_boundary(team_topics)
    remote_health: Mapping[str, object] = {}
    if not args.flight_only and args.perception_backend == "remote":
        try:
            remote_health = _verify_remote_backend(
                args.remote_server_url,
                args.remote_model_name,
                args.remote_model_sha256,
            )
        except SystemExit:
            raise
        except Exception as exc:
            raise SystemExit(
                "upper-host inference preflight failed: {}".format(exc)
            )
    deploy = WORKSPACE.parent / "deploy_zhihang.sh"
    model = args.model.expanduser().resolve()
    if not deploy.is_file():
        raise SystemExit("deploy_zhihang.sh is missing")
    selected_model_sha256 = (
        args.remote_model_sha256
        if args.perception_backend == "remote" and not args.flight_only
        else EXPECTED_MODEL_SHA256
    )
    if not model.is_file() or _sha256(model) != selected_model_sha256:
        raise SystemExit(
            "the selected audited ONNX model is missing or has a different SHA256")
    status = _command(("git", "status", "--porcelain"), check=True).stdout.strip()
    if status and not args.development_dirty_smoke:
        raise SystemExit("P2 campaign requires a clean Git worktree")
    required_free_gib = (
        # The subsequent measured capacity pilot still fail-closes at the
        # 16 GiB airborne reserve.  Three GiB before pilot is enough for its
        # bounded raw development-frame sample without rejecting a healthy
        # dataset run solely because df rounds down from 20 GiB.  The measured
        # capacity forecast remains the authority for the 16 GiB reserve.
        18
        if args.dataset_collection
        else 9
        if args.development_dirty_smoke
        else 10
        if (args.flight_only or mode == SMOKE_CAMPAIGN_MODE)
        else 12
    )
    if _free_bytes(WORKSPACE) < required_free_gib * GIB:
        raise SystemExit(
            "P2 campaign requires at least {} GiB free".format(
                required_free_gib
            )
        )
    commit = _command(("git", "rev-parse", "HEAD")).stdout.strip()
    dry_payload = {
        "ready": True,
        "campaign_mode": mode,
        "qualification_scope": (
            "dataset_collection" if args.dataset_collection
            else "patrol_only" if args.flight_only else "integrated"
        ),
        "qualification_eligible": mode == FULL_CAMPAIGN_MODE and not args.dataset_collection,
        "official_start_mode": (
            "competition" if mode == FULL_CAMPAIGN_MODE else "start"
        ),
        "official_score_bag_required": bool(
            mode == FULL_CAMPAIGN_MODE and not args.flight_only
        ),
        "official_score_topics": list(OFFICIAL_SCORE_TOPICS),
        "development_dirty_smoke": args.development_dirty_smoke,
        "worktree_dirty": bool(status),
        "perception_backend": args.perception_backend,
        "remote_inference_health": dict(remote_health),
        "remote_model_name": args.remote_model_name,
        "remote_model_sha256": args.remote_model_sha256,
        "remote_runtime_config": args.remote_runtime_config,
        "record_inference_images": record_inference_images,
        "record_dataset_images": record_dataset_images,
        "perception_required_for_flight": not record_dataset_images,
        "collection_label": str(args.collection_label).strip(),
        "airborne_reserve_gib": 16 if args.dataset_collection else 8,
        "smoke_return_after_sim_sec": args.smoke_return_after_sim_sec,
        "dispatch_ready_stable_wall_sec": args.dispatch_ready_stable_wall_sec,
        "fleet_start_rpc_timeout_sec": FLEET_START_RPC_TIMEOUT_SEC,
        "px4_speed_profile": [
            {"parameter": name, "target": target}
            for name, target in PX4_SPEED_PROFILE
        ],
        "px4_speed_readback_profile": [
            {"parameter": name, "target": target}
            for name, target in PX4_SPEED_READBACK_PROFILE
        ],
        "capacity_forecast_sim_sec": forecast_sim_sec,
        "git_commit": commit,
        "gui": not args.headless,
        "model": str(model),
        "model_sha256": selected_model_sha256,
        "plan_id": PLAN_ID,
        "plan_hash": PLAN_HASH,
        "free_gib": _free_bytes(WORKSPACE) / GIB,
        "required_free_gib": required_free_gib,
        "team_topic_count": len(team_topics),
        "truth_topics": list(TRUTH_TOPICS),
        "px4_speed_profile_requested": [
            {"parameter": name, "target": target}
            for name, target in PX4_SPEED_PROFILE
        ],
        "px4_speed_readback_required": [
            {"parameter": name, "target": target}
            for name, target in PX4_SPEED_READBACK_PROFILE
        ],
    }
    if args.dry_run:
        print(json.dumps(dry_payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    campaign_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    campaign_dir = WORKSPACE / "output/p2_campaigns" / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=False)
    started_wall = time.time()
    state_path = campaign_dir / "campaign_state.json"
    report: Dict[str, object] = {
        "schema_version": 2,
        "run_id": campaign_id,
        "status": "STARTING",
        "passed": False,
        "campaign_mode": mode,
        "qualification_scope": (
            "dataset_collection" if args.dataset_collection
            else "patrol_only" if args.flight_only else "integrated"
        ),
        "qualification_eligible": mode == FULL_CAMPAIGN_MODE and not args.dataset_collection,
        "official_start_mode": (
            "competition" if mode == FULL_CAMPAIGN_MODE else "start"
        ),
        "official_score_bag_required": bool(
            mode == FULL_CAMPAIGN_MODE and not args.flight_only
        ),
        "official_score_topics": list(OFFICIAL_SCORE_TOPICS),
        "development_dirty_smoke": args.development_dirty_smoke,
        "worktree_dirty": bool(status),
        "perception_backend": args.perception_backend,
        "remote_inference_health": dict(remote_health),
        "remote_model_name": args.remote_model_name,
        "remote_model_sha256": args.remote_model_sha256,
        "remote_runtime_config": args.remote_runtime_config,
        "record_inference_images": record_inference_images,
        "record_dataset_images": record_dataset_images,
        "perception_required_for_flight": not record_dataset_images,
        "collection_label": str(args.collection_label).strip(),
        "smoke_return_after_sim_sec": args.smoke_return_after_sim_sec,
        "git_commit": commit,
        "model_sha256": selected_model_sha256,
        "plan_id": PLAN_ID,
        "plan_hash": PLAN_HASH,
        "team_topics": list(team_topics),
        "truth_topics": list(TRUTH_TOPICS),
    }
    _atomic_json(state_path, report)

    monitor: Optional[FleetMonitor] = None
    team: Optional[ManagedProcess] = None
    truth: Optional[ManagedProcess] = None
    team_bag_process: Optional[ManagedProcess] = None
    truth_bag_process: Optional[ManagedProcess] = None
    official_lifecycle = OfficialEnvironmentState()
    environment_started = False
    team_started = False
    fleet_started = False
    fleet_start_attempted = False
    fleet_start_explicitly_rejected = False
    grounded = False
    flight_complete = False
    smoke_return_requested = False
    smoke_return_accepted = False
    error = ""
    team_bag = campaign_dir / "team.bag"
    truth_bag = campaign_dir / "truth.bag"
    simulation_run_id = ""
    simulation_run_dir: Optional[Path] = None
    forecast: Mapping[str, object] = {}
    dispatch_health_gate: Mapping[str, object] = {}
    px4_speed_profile: Mapping[str, object] = {}
    official_start_attempts: List[Mapping[str, object]] = []
    official_score_live_gate: Mapping[str, object] = {
        "passed": False,
        "required": bool(mode == FULL_CAMPAIGN_MODE and not args.flight_only),
    }
    safety_shutdown: Mapping[str, object] = {}
    smoke_airborne_tracker = FleetAirborneTracker()
    smoke_all_airborne_sim_start: Optional[float] = None

    try:
        environment = os.environ.copy()
        environment["ZH_QUALIFICATION_RUN"] = (
            "false" if (args.development_dirty_smoke or args.dataset_collection) else "true"
        )
        _start_official_environment(
            deploy,
            campaign_dir,
            headless=args.headless,
            environment=environment,
            attempts=official_start_attempts,
            lifecycle=official_lifecycle,
            record_score_bag=(mode == FULL_CAMPAIGN_MODE),
        )
        environment_started = True
        current_run = WORKSPACE / "output/simulation/.runtime/current_run"
        if not current_run.is_file():
            raise CampaignError("deploy did not publish a managed simulation run")
        simulation_run_dir = Path(
            current_run.read_text(encoding="utf-8").strip()
        ).resolve()
        simulation_run_id = simulation_run_dir.name

        import rospy

        rospy.init_node("zhihang_p2_campaign_runner", anonymous=False, disable_signals=True)
        monitor = FleetMonitor(rospy)
        first_sim = rospy.Time.now().to_sec()
        _wait(
            lambda: rospy.Time.now().to_sec() > first_sim,
            30.0,
            "advancing ROS simulation clock",
        )
        _wait(monitor.cleanup_safe, 45.0, "three fresh grounded UAVs")

        px4_speed_profile = _configure_px4_speed_profile(campaign_dir)
        report["px4_speed_profile"] = px4_speed_profile
        _atomic_json(state_path, report)

        team = _start_team_stack(
            campaign_dir, model,
            record_inference_images=record_inference_images,
            record_dataset_images=record_dataset_images,
            flight_only=args.flight_only,
            perception_backend=args.perception_backend,
            remote_server_url=args.remote_server_url,
            remote_runtime_config=args.remote_runtime_config,
            remote_model_name=args.remote_model_name,
            remote_model_sha256=args.remote_model_sha256,
            require_clean_git_for_control=not args.development_dirty_smoke,
            enable_official_publish=(mode == FULL_CAMPAIGN_MODE and not args.dataset_collection))
        team_started = True
        truth = _start_truth_sampler(campaign_dir)
        _wait(
            monitor.ready,
            300.0,
            "authorized healthy fleet preflight",
            (team, truth),
            0.5,
        )
        _wait(
            lambda: _command(
                ("rostopic", "info", TRUTH_TOPICS[0]), timeout=5.0, check=False
            ).returncode == 0,
            30.0,
            "offline truth topic",
            (team, truth),
            1.0,
        )

        team_bag_process = _start_bag(
            "team_bag", team_bag, team_topics, campaign_dir / "team_bag.log"
        )
        truth_bag_process = _start_bag(
            "truth_bag", truth_bag, TRUTH_TOPICS, campaign_dir / "truth_bag.log"
        )
        _wait(
            lambda: _active_bag_size(team_bag) > 0 and _active_bag_size(truth_bag) > 0,
            30.0,
            "both evidence bags writing",
            (team, truth, team_bag_process, truth_bag_process),
        )

        pilot_wall_start = time.monotonic()
        pilot_sim_start = rospy.Time.now().to_sec()
        pilot_bytes_start = _active_bag_size(team_bag) + _active_bag_size(truth_bag)
        airborne_reserve_gib = 16 if args.dataset_collection else 8
        while time.monotonic() - pilot_wall_start < args.pilot_wall_sec:
            for process in (team, truth, team_bag_process, truth_bag_process):
                if not process.alive():
                    raise CampaignError("{} exited during capacity pilot".format(process.name))
            if _free_bytes(WORKSPACE) < airborne_reserve_gib * GIB:
                raise CampaignError(
                    "disk fell below {} GiB during grounded capacity pilot".format(
                        airborne_reserve_gib
                    )
                )
            time.sleep(0.5)
        pilot_wall = time.monotonic() - pilot_wall_start
        pilot_sim = rospy.Time.now().to_sec() - pilot_sim_start
        pilot_bytes = (
            _active_bag_size(team_bag)
            + _active_bag_size(truth_bag)
            - pilot_bytes_start
        )
        forecast = forecast_evidence(
            bytes_written=max(0, pilot_bytes),
            pilot_wall_sec=pilot_wall,
            pilot_sim_sec=pilot_sim,
            expected_remaining_sim_sec=forecast_sim_sec,
            free_bytes=_free_bytes(WORKSPACE),
            reserve_bytes=airborne_reserve_gib * GIB,
        )
        forecast = dict(forecast)
        forecast["campaign_forecast_sim_sec"] = forecast_sim_sec
        _atomic_json(campaign_dir / "capacity_forecast.json", dict(forecast))
        if not bool(forecast["accepted"]):
            raise CampaignError(
                "measured bag/RTF forecast would violate the {} GiB reserve".format(
                    airborne_reserve_gib
                )
            )

        dispatch_health_gate = _wait_continuous_ready(
            monitor,
            300.0,
            stable_sec=args.dispatch_ready_stable_wall_sec,
            processes=(team, truth, team_bag_process, truth_bag_process),
        )
        _atomic_json(
            campaign_dir / "dispatch_health_gate.json", dict(dispatch_health_gate)
        )
        # Mark the transaction before entering the bounded RPC.  A timeout,
        # malformed response, or connection loss is an uncertain dispatch and
        # therefore requires an immediate best-effort RETURN during recovery.
        fleet_start_attempted = True
        # The checked-in manager has a 55 s server-side forward-transaction
        # deadline. A failure may then spend at most one concurrent directive
        # budget plus join margin (2.0 + 0.25 s) on fail-closed fan-out;
        # 55 + 2 + 0.25 remains strictly below this killable 60 s client bound.
        response = _call_trigger(
            "/team/fleet/start", timeout=FLEET_START_RPC_TIMEOUT_SEC
        )
        if not response.success:
            fleet_start_explicitly_rejected = True
            raise CampaignError("fleet start was rejected: {}".format(response.message))
        fleet_started = True
        report["status"] = "ACTIVE"
        _atomic_json(state_path, report)
        flight_sim_start = rospy.Time.now().to_sec()
        flight_wall_start = time.monotonic()
        while True:
            progress, progress_age = monitor.snapshot()
            if progress is None or progress_age > FLEET_PROGRESS_MAX_AGE_SEC:
                raise CampaignError("fleet progress became missing or stale")
            if mode == SMOKE_CAMPAIGN_MODE:
                all_airborne = smoke_airborne_tracker.observe(monitor.evidence())
                report["smoke_airborne_uavs"] = sorted(
                    smoke_airborne_tracker.observed_indices
                )
                if all_airborne and smoke_all_airborne_sim_start is None:
                    smoke_all_airborne_sim_start = rospy.Time.now().to_sec()
                    report["smoke_all_airborne_at_sim_sec"] = (
                        smoke_all_airborne_sim_start
                    )
                    _atomic_json(state_path, report)
            if _fleet_progress_is_successful_terminal(
                progress,
                mode=mode,
                smoke_return_requested=smoke_return_requested,
            ):
                flight_complete = True
                break
            for process in (team, truth, team_bag_process, truth_bag_process):
                if not process.alive():
                    raise CampaignError("{} exited during fleet flight".format(process.name))
            if _free_bytes(WORKSPACE) < airborne_reserve_gib * GIB:
                raise CampaignError(
                    "disk fell below the {} GiB airborne reserve".format(
                        airborne_reserve_gib
                    )
                )
            if rospy.Time.now().to_sec() - flight_sim_start > args.max_sim_sec:
                raise CampaignError("fleet exceeded the bounded simulation-time limit")
            if time.monotonic() - flight_wall_start > args.max_wall_sec:
                raise CampaignError("fleet exceeded the bounded wall-time limit")
            if (
                mode == SMOKE_CAMPAIGN_MODE
                and not smoke_return_requested
                and smoke_all_airborne_sim_start is not None
                and rospy.Time.now().to_sec() - smoke_all_airborne_sim_start
                >= float(args.smoke_return_after_sim_sec)
            ):
                smoke_return_requested = True
                returned = _call_trigger("/team/fleet/return_home", timeout=20.0)
                smoke_return_accepted = bool(returned.success)
                report["smoke_return_response"] = {
                    "success": bool(returned.success),
                    "message": str(returned.message),
                    "requested_at_sim_sec": rospy.Time.now().to_sec(),
                    "elapsed_after_all_airborne_sim_sec": (
                        rospy.Time.now().to_sec() - smoke_all_airborne_sim_start
                    ),
                }
                _atomic_json(state_path, report)
                if not returned.success:
                    raise CampaignError(
                        "smoke return was rejected: {}".format(returned.message)
                    )
            time.sleep(0.5)

        grounded = _wait_continuous_ground(
            monitor, 180.0, require_terminal=True
        )
        if not grounded:
            raise CampaignError("COMPLETE lacked continuous fresh three-UAV ground evidence")
        if mode == FULL_CAMPAIGN_MODE and not args.flight_only:
            official_score_live_gate = dict(_wait_for_live_official_scores())
            official_score_live_gate["required"] = True
    except (Exception, KeyboardInterrupt) as exc:
        error = "{}: {}".format(type(exc).__name__, exc)
        report["error"] = error
    finally:
        # Once a start RPC has crossed the process boundary, only an explicit
        # negative reply proves it was rejected.  On every other uncertain or
        # airborne path, issue a wall-bounded RETURN *before* closing bags or
        # the truth producer so the safety transaction itself remains visible.
        return_required = bool(
            not grounded
            and _safety_return_required(
                fleet_start_attempted=fleet_start_attempted,
                fleet_start_explicitly_rejected=fleet_start_explicitly_rejected,
                monitor=monitor,
            )
        )
        safety_shutdown = _safety_first_evidence_shutdown(
            campaign_dir,
            return_required=return_required,
            reason=error or "normal terminal evidence closure",
            recorders=(team_bag_process, truth_bag_process),
            truth=truth,
        )
        if safety_shutdown.get("errors") and not error:
            error = "; ".join(
                str(item) for item in safety_shutdown.get("errors", ())
            )

        cleanup_not_required = not official_lifecycle.environment_may_exist
        if (
            official_lifecycle.environment_may_exist
            and monitor is not None
            and not grounded
        ):
            grounded = _wait_continuous_ground(
                monitor,
                args.recovery_wall_sec,
                require_terminal=fleet_start_attempted,
            )

        # If no team control stack or fleet transaction ever existed, a second
        # bounded deploy stop is conservative even without MAVROS ground proof;
        # it cleans a potentially partial first cold start.  Otherwise retain
        # the long-standing rule that flight/control processes stay alive until
        # fresh three-aircraft ground evidence exists.
        no_control_ever_started = not team_started and not fleet_start_attempted
        cleanup_authorized = grounded or cleanup_not_required or no_control_ever_started
        if cleanup_authorized:
            if team_started and team is not None:
                try:
                    team.stop()
                except Exception as exc:
                    error = error or "team cleanup failed: {}".format(exc)
            if official_lifecycle.environment_may_exist:
                try:
                    stopped = _command(
                        (str(deploy), "stop"),
                        cwd=deploy.parent,
                        timeout=180.0,
                        check=False,
                    )
                    (campaign_dir / "official_stop.log").write_text(
                        stopped.stdout, encoding="utf-8"
                    )
                    if stopped.returncode != 0:
                        official_lifecycle.cleanup_uncertain = True
                        marker = _write_uncertain_environment_marker(
                            campaign_dir,
                            "final deploy stop exited {}".format(stopped.returncode),
                        )
                        report["official_environment_cleanup_uncertain_marker"] = str(marker)
                        error = error or "deploy stop rejected: {}".format(
                            stopped.stdout.strip()
                        )
                    else:
                        official_lifecycle.environment_may_exist = False
                        official_lifecycle.cleanup_uncertain = False
                except subprocess.TimeoutExpired as exc:
                    (campaign_dir / "official_stop.log").write_text(
                        _timeout_output(exc), encoding="utf-8"
                    )
                    official_lifecycle.cleanup_uncertain = True
                    marker = _write_uncertain_environment_marker(
                        campaign_dir, "final deploy stop timed out"
                    )
                    report["official_environment_cleanup_uncertain_marker"] = str(marker)
                    error = error or "deploy stop exceeded its 180s cleanup bound"
        elif official_lifecycle.environment_may_exist:
            if team_started and team is not None:
                team.close_log()
            marker = campaign_dir / "AIRBORNE_STACK_PRESERVED.txt"
            marker.write_text(
                "Three fresh connected + disarmed + ON_GROUND streams were not obtained.\n"
                + (
                    "The team mission/watchdog stack and official simulator remain running.\n"
                    if team_started
                    else "The official simulator remains running; the team stack was not started.\n"
                )
                + "Do not clean processes until every aircraft has landed and disarmed.\n",
                encoding="utf-8",
            )
            report["airborne_stack_preserved"] = str(marker)

    official_score_validation: Mapping[str, object] = {
        "passed": False,
        "required": bool(mode == FULL_CAMPAIGN_MODE and not args.flight_only),
        "reason": "not required for this evidence mode",
    }
    if mode == FULL_CAMPAIGN_MODE and not args.flight_only:
        if official_lifecycle.environment_may_exist:
            official_score_validation = {
                "passed": False,
                "required": True,
                "reason": "official environment was not safely stopped; score1.bag is not closed",
            }
            error = error or str(official_score_validation["reason"])
        elif simulation_run_dir is None:
            official_score_validation = {
                "passed": False,
                "required": True,
                "reason": "official simulation run directory is unavailable",
            }
            error = error or str(official_score_validation["reason"])
        else:
            source_score_bag = simulation_run_dir / "bag/score1.bag"
            campaign_score_bag = campaign_dir / "score1.bag"
            try:
                # Keep the official filename next to the qualification report
                # without consuming a second bag-sized block allocation.
                os.link(str(source_score_bag), str(campaign_score_bag))
                official_score_validation = dict(
                    _validate_official_score_bag(campaign_score_bag)
                )
                official_score_validation["required"] = True
                official_score_validation["source_path"] = str(source_score_bag)
            except Exception as exc:
                official_score_validation = {
                    "passed": False,
                    "required": True,
                    "path": str(campaign_score_bag),
                    "source_path": str(source_score_bag),
                    "reason": "{}: {}".format(type(exc).__name__, exc),
                }
                error = error or "official score bag rejected: {}".format(exc)

    report.update(
        {
            "status": "FINALIZING",
            "fleet_terminal_complete": flight_complete,
            "grounded_cleanup_proof": grounded,
            "environment_started": environment_started,
            "official_environment_may_exist": (
                official_lifecycle.environment_may_exist
            ),
            "official_environment_cleanup_uncertain": (
                official_lifecycle.cleanup_uncertain
            ),
            "team_started": team_started,
            "fleet_started": fleet_started,
            "fleet_start_attempted": fleet_start_attempted,
            "fleet_start_explicitly_rejected": (
                fleet_start_explicitly_rejected
            ),
            "official_start_attempts": official_start_attempts,
            "simulation_run_id": simulation_run_id,
            "official_score_bag": dict(official_score_validation),
            "official_score_live_gate": dict(official_score_live_gate),
            "capacity_forecast": dict(forecast),
            "dispatch_health_gate": dict(dispatch_health_gate),
            "px4_speed_profile": px4_speed_profile,
            "phase_history": [] if monitor is None else monitor.phase_history,
            "smoke_return_requested": smoke_return_requested,
            "smoke_return_accepted": smoke_return_accepted,
            "smoke_airborne_uavs": sorted(
                smoke_airborne_tracker.observed_indices
            ),
            "smoke_missing_airborne_uavs": list(
                smoke_airborne_tracker.missing_indices
            ),
            "smoke_all_airborne_at_sim_sec": smoke_all_airborne_sim_start,
            "safety_first_shutdown": dict(safety_shutdown),
        }
    )
    uncertain_marker = campaign_dir / "OFFICIAL_ENVIRONMENT_CLEANUP_UNCERTAIN.txt"
    if uncertain_marker.is_file():
        report["official_environment_cleanup_uncertain_marker"] = str(
            uncertain_marker
        )
    if error:
        report["error"] = error

    full_validation: Mapping[str, object] = {
        "accepted": False,
        "failures": ["full-flight validation was not run"],
        "vehicles": [],
        "artifacts": [],
    }
    if mode == FULL_CAMPAIGN_MODE:
        if flight_complete and grounded and not error:
            full_validation = _qualify_full_flight_runs(
                started_wall,
                campaign_dir,
                expected_git_commit=commit,
                expected_sim_run_id=simulation_run_id,
            )
            if not bool(full_validation["accepted"]):
                error = "full P2 per-UAV evidence rejected: {}".format(
                    "; ".join(str(item) for item in full_validation["failures"])
                )
                report["error"] = error
        else:
            full_validation = {
                "accepted": False,
                "failures": [
                    "fleet terminal, ground, and error-free prerequisites were not met"
                ],
                "vehicles": [],
                "artifacts": _flight_run_inventory(started_wall),
            }
        report["full_flight_validation"] = dict(full_validation)
        report["flight_runs"] = list(full_validation.get("artifacts", ()))
    else:
        report["full_flight_validation"] = {
            "accepted": False,
            "failures": [
                "not applicable: {} evidence is permanently non-qualifying".format(
                    "dataset collection" if mode == DATASET_COLLECTION_MODE else "smoke"
                )
            ],
            "vehicles": [],
            "artifacts": [],
        }
        report["flight_runs"] = _flight_run_inventory(started_wall)

    report["smoke_operational_passed"] = smoke_operational_passed(
        mode,
        fleet_complete=flight_complete,
        grounded=grounded,
        return_requested=smoke_return_requested,
        return_accepted=smoke_return_accepted,
        all_uavs_airborne_proven=smoke_airborne_tracker.complete,
        timer_started_after_airborne=smoke_all_airborne_sim_start is not None,
        error_free=not error,
        team_bag_closed=team_bag.is_file(),
        truth_bag_closed=truth_bag.is_file(),
    )
    if report["smoke_operational_passed"]:
        report["status"] = "SMOKE_EVIDENCE_CLOSED_NON_QUALIFYING"

    report["dataset_collection_passed"] = bool(
        mode == DATASET_COLLECTION_MODE
        and flight_complete
        and grounded
        and not error
        and team_bag.is_file()
        and truth_bag.is_file()
    )

    # Only immutable, closed bags can become evidence.  Smoke evidence receives
    # the same hashes and manifest, but is never sent to the P2 acceptance
    # evaluator and can never set the top-level ``passed`` field.
    if team_bag.is_file() and truth_bag.is_file() and grounded:
        try:
            separation_audit = _audit_fleet_separation(team_bag)
        except Exception as exc:
            separation_audit = {
                "passed_without_warning": False,
                "error": "{}: {}".format(type(exc).__name__, exc),
            }
        report["fleet_separation_audit"] = dict(separation_audit)
        _atomic_json(campaign_dir / "fleet_separation_audit.json", separation_audit)
        evidence = {
            "team_bag": _sha256(team_bag),
            "truth_bag": _sha256(truth_bag),
        }
        report["evidence_sha256"] = evidence
        report["evidence_bytes"] = {
            "team_bag": team_bag.stat().st_size,
            "truth_bag": truth_bag.stat().st_size,
        }
        _atomic_text(
            campaign_dir / "SHA256SUMS.txt",
            "{}  team.bag\n{}  truth.bag\n".format(
                evidence["team_bag"], evidence["truth_bag"]
            ),
        )
        try:
            scene_fingerprint = _truth_scene_fingerprint(truth_bag)
            report["scene_fingerprint"] = dict(scene_fingerprint)
            _atomic_json(campaign_dir / "scene_fingerprint.json", scene_fingerprint)
        except Exception as exc:
            error = error or "scene fingerprint failed: {}".format(exc)
            report["error"] = error
            report["dataset_collection_passed"] = False
        # This file is immutable input evidence, not a verdict.  It is written
        # once before the offline evaluator runs and therefore must not inherit
        # a provisional/final status that can conflict with campaign_report.
        manifest = _closed_evidence_manifest(report)
        manifest_path = campaign_dir / "run_manifest.json"
        _atomic_json(manifest_path, manifest)
        report["run_manifest_sha256"] = _sha256(manifest_path)
        report["run_manifest_status"] = manifest["status"]
        if (
            mode == FULL_CAMPAIGN_MODE
            and bool(full_validation["accepted"])
            and flight_complete
            and not error
            and not args.flight_only
        ):
            # The evaluator deliberately rejects files that have not remained
            # closed long enough to rule out a recorder/flush race.
            time.sleep(2.1)
            evaluation_dir = campaign_dir / "offline_report"
            try:
                evaluated = _command(
                    (
                        sys.executable,
                        WORKSPACE / "tools/offline_eval/evaluate_bags.py",
                        "--team-bag",
                        team_bag,
                        "--truth-bag",
                        truth_bag,
                        "--manifest",
                        manifest_path,
                        "--config",
                        WORKSPACE / "tools/offline_eval/config/p2_acceptance.yaml",
                        "--output",
                        evaluation_dir,
                        "--offline-truth-authorization",
                        TRUTH_TOKEN,
                    ),
                    timeout=900.0,
                    check=False,
                )
                (campaign_dir / "offline_evaluator.log").write_text(
                    evaluated.stdout, encoding="utf-8"
                )
                report["offline_evaluator_returncode"] = evaluated.returncode
                offline_report_path = evaluation_dir / "report.json"
                offline_report = _validate_offline_evaluator_result(
                    returncode=int(evaluated.returncode),
                    report_path=offline_report_path,
                    expected_run_id=campaign_id,
                    expected_evidence_sha256=evidence,
                )
                report["offline_acceptance_report"] = {
                    "path": str(offline_report_path),
                    "sha256": _sha256(offline_report_path),
                    "schema_version": offline_report["schema_version"],
                    "manifest_run_id": offline_report["manifest_run_id"],
                    "checks": dict(offline_report["checks"]),
                    "evidence_sha256": dict(offline_report["evidence_sha256"]),
                }
                report["offline_acceptance_passed"] = True
            except subprocess.TimeoutExpired as exc:
                (campaign_dir / "offline_evaluator.log").write_text(
                    _timeout_output(exc), encoding="utf-8"
                )
                error = error or "offline evaluator exceeded its 900s bound"
                report["error"] = error
                report["offline_evaluator_returncode"] = None
                report["offline_acceptance_passed"] = False
            except Exception as exc:
                error = error or "offline evaluator evidence rejected: {}".format(exc)
                report["error"] = error
                report["offline_acceptance_passed"] = False
        else:
            report["offline_acceptance_passed"] = False
            if args.flight_only and mode == FULL_CAMPAIGN_MODE:
                report["offline_acceptance_skipped_reason"] = (
                    "not applicable: patrol-only qualification"
                )
            else:
                report["offline_acceptance_skipped_reason"] = (
                    "non-qualification {} mode".format(
                        "dataset collection" if mode == DATASET_COLLECTION_MODE else "smoke"
                    )
                    if mode in (SMOKE_CAMPAIGN_MODE, DATASET_COLLECTION_MODE)
                    else "full-flight prerequisites or per-UAV evidence did not pass"
                )
    else:
        report["offline_acceptance_passed"] = False
        report["offline_acceptance_skipped_reason"] = (
            "closed team/truth bags with ground proof are unavailable"
        )

    patrol_acceptance_passed = bool(
        mode == FULL_CAMPAIGN_MODE
        and flight_complete
        and grounded
        and not error
        and bool(full_validation["accepted"])
        and report.get("fleet_separation_audit", {}).get(
            "passed_without_warning"
        ) is True
    )
    report["patrol_acceptance_passed"] = patrol_acceptance_passed
    if args.flight_only:
        report["passed"] = patrol_acceptance_passed
    else:
        report["passed"] = full_qualification_passed(
            mode,
            fleet_complete=flight_complete,
            grounded=grounded,
            error_free=not error,
            vehicle_artifacts_accepted=bool(full_validation["accepted"]),
            offline_acceptance_passed=(
                report.get("offline_acceptance_passed") is True
            ),
        )
    if report["passed"]:
        report["status"] = "COMPLETE"
    elif report["dataset_collection_passed"]:
        report["status"] = "DATASET_COLLECTION_CLOSED_NON_QUALIFYING"
    elif report["smoke_operational_passed"]:
        report["status"] = "SMOKE_COMPLETE_NON_QUALIFYING"
    else:
        report["status"] = "FAILED"
    _atomic_json(campaign_dir / "campaign_report.json", report)
    _atomic_json(state_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if (
        report["passed"]
        or report["smoke_operational_passed"]
        or report["dataset_collection_passed"]
    ) else 2


if __name__ == "__main__":
    raise SystemExit(main())
