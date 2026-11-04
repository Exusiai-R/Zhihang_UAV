#!/usr/bin/env python3
"""Run three cold-start P1 uav0 qualification flights with bounded cleanup."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Dict, List, Optional


TEAM_TOPICS = (
    "/clock",
    "/standard_vtol_0/mavros/state",
    "/standard_vtol_0/mavros/extended_state",
    "/standard_vtol_0/mavros/local_position/pose",
    "/standard_vtol_0/mavros/local_position/velocity_local",
    "/standard_vtol_0/camera/camera_info",
    "/team/perception/uav0/detections",
    "/team/perception/uav0/ready",
    "/team/perception/uav0/status",
    "/team/localization/uav0/observation_batches",
    "/team/localization/uav0/ready",
    "/team/localization/uav0/status",
    "/team/fusion/static_targets",
    "/team/fusion/dynamic_tracks",
    "/team/fusion/ready",
    "/team/fusion/status",
    "/team/perception/uav0/pipeline_health",
    "/team/single_uav/mission_state",
    "/team/single_uav/status",
    "/team/single_uav/watchdog/ready",
    "/team/single_uav/watchdog/tripped",
    "/team/qualification/uav0/inference_image/compressed",
)


class CampaignError(RuntimeError):
    pass


def _run(
    args, *, cwd: Path, timeout: float = 30.0, check: bool = True,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        tuple(str(item) for item in args), cwd=str(cwd), stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, universal_newlines=True, timeout=timeout,
        check=False, env=env,
    )
    if check and result.returncode != 0:
        raise CampaignError("command failed: {}\n{}".format(" ".join(map(str, args)), result.stdout))
    return result


def _timeout_output(exc: subprocess.TimeoutExpired) -> str:
    output = exc.stdout or ""
    if isinstance(output, bytes):
        output = output.decode("utf-8", errors="replace")
    return str(output)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _free_gib(path: Path) -> float:
    stat = os.statvfs(str(path))
    return stat.f_bavail * stat.f_frsize / float(1024 ** 3)


def _topic_yaml(topic: str, workspace: Path, timeout: float = 6.0) -> Optional[Dict[str, object]]:
    result = _run(("timeout", str(timeout), "rostopic", "echo", "-n", "1", topic), cwd=workspace, timeout=timeout + 2, check=False)
    if result.returncode != 0:
        return None
    try:
        import yaml
        value = yaml.safe_load(result.stdout.split("---", 1)[0])
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def _mission_state(workspace: Path) -> Optional[str]:
    value = _topic_yaml("/team/single_uav/mission_state", workspace)
    return None if not value else str(value.get("data", ""))


def _wait_continuous_ground(
    workspace: Path,
    timeout_sec: float,
    *,
    require_terminal: bool,
    stable_sec: float = 3.0,
) -> bool:
    """Run one subscriber process for coherent continuous ground proof.

    Spawning repeated ``rostopic echo`` processes both distorted coherence on
    the constrained VM and could miss an unsafe update between polls.  The ROS
    helper holds three subscriptions for the complete proof window and exits 0
    only after three continuous wall-clock seconds of safe evidence.
    """

    command = [
        "rosrun",
        "zhihang_single_uav",
        "continuous_ground_proof_node.py",
        "--timeout-sec",
        str(float(timeout_sec)),
        "--stable-sec",
        str(float(stable_sec)),
        "--state-max-age-sec",
        "6.0",
        "--extended-max-age-sec",
        "4.0",
        "--status-max-age-sec",
        "2.5",
        "--max-span-sec",
        "6.0",
        "--minimum-samples",
        "2",
    ]
    if require_terminal:
        command.append("--require-terminal")
    try:
        result = _run(
            command,
            cwd=workspace,
            timeout=float(timeout_sec) + 10.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        diagnostic = {
            "passed": False,
            "outcome": "RUNNER_TIMEOUT",
            "exit_code": 2,
            "error": "ground-proof helper exceeded its outer timeout",
            "helper_output": _timeout_output(exc),
        }
        sys.stderr.write(json.dumps(diagnostic, sort_keys=True) + "\n")
        return False
    if result.returncode != 0:
        output = result.stdout.strip()
        if output:
            sys.stderr.write(output + "\n")
        else:
            sys.stderr.write(
                json.dumps(
                    {
                        "passed": False,
                        "outcome": "HELPER_FAILED_WITHOUT_DIAGNOSTIC",
                        "exit_code": result.returncode,
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        return False
    return True


def _wait_until(predicate, timeout_sec: float, interval_sec: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_sec)
    return False


def _stop_child(process: Optional[subprocess.Popen], sig=signal.SIGINT, timeout=20.0) -> None:
    if process is None or process.poll() is not None:
        return
    for stop_signal, wait_sec in (
        (sig, timeout),
        (signal.SIGTERM, 10.0),
        (signal.SIGKILL, 5.0),
    ):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, stop_signal)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait_sec)
            return
        except subprocess.TimeoutExpired:
            continue


def _newest_flight_dir(root: Path, since: float) -> Path:
    candidates = [
        path for path in root.glob("*_uav0_*")
        if path.is_dir() and path.stat().st_mtime >= since - 2.0
        and (path / "mission_summary.json").is_file()
    ]
    if not candidates:
        raise CampaignError("no terminal flight recorder directory was produced")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _start_mission(workspace: Path, timeout_sec: float = 180.0) -> str:
    deadline = time.monotonic() + timeout_sec
    last = "service unavailable"
    while time.monotonic() < deadline:
        result = _run(
            ("timeout", "8", "rosservice", "call", "/team/single_uav/start"),
            cwd=workspace, timeout=10, check=False,
        )
        last = result.stdout.strip()
        if result.returncode == 0 and "success: True" in result.stdout:
            return last
        if "mission state is" in result.stdout and "WAIT_READY" not in result.stdout:
            raise CampaignError("mission left WAIT_READY before acceptance: " + last)
        time.sleep(2.0)
    raise CampaignError("mission start was not accepted: " + last)


def _best_effort_return_home(
    workspace: Path,
    log_path: Path,
) -> bool:
    """Request recovery without allowing a hung CLI to skip later safeguards."""

    try:
        result = _run(
            ("rosservice", "call", "/team/single_uav/return_home"),
            cwd=workspace,
            timeout=10.0,
            check=False,
        )
        output = result.stdout
        accepted = result.returncode == 0 and "success: True" in output
    except subprocess.TimeoutExpired as exc:
        output = _timeout_output(exc)
        output += "\nreturn-home RPC exceeded its 10s wall-time bound\n"
        accepted = False
    log_path.write_text(output, encoding="utf-8")
    return accepted


def run_round(
    workspace: Path, deploy: Path, campaign_dir: Path, index: int,
    *, gui: bool, mission_timeout_sec: float,
) -> Dict[str, object]:
    if _free_gib(workspace) < 12.0:
        raise CampaignError("qualification requires at least 12 GiB free")
    round_dir = campaign_dir / "round_{:02d}".format(index)
    round_dir.mkdir(parents=True, exist_ok=False)
    started_wall = time.time()
    launch_process = None
    bag_process = None
    launch_stream = None
    bag_stream = None
    returned_for_failure = False
    environment_started = False
    official_start_attempted = False
    mission_start_attempted = False
    try:
        command = (str(deploy), "start") + (() if gui else ("--headless",))
        deploy_environment = os.environ.copy()
        deploy_environment["ZH_QUALIFICATION_RUN"] = "true"
        start_failures = []
        for attempt in range(1, 4):
            official_start_attempted = True
            try:
                result = _run(
                    command,
                    cwd=deploy.parent,
                    timeout=300.0,
                    check=False,
                    env=deploy_environment,
                )
                returncode = result.returncode
                output = result.stdout
            except subprocess.TimeoutExpired as exc:
                returncode = None
                output = _timeout_output(exc)
                output += "\nofficial start exceeded its 300s wall-time bound\n"
            (round_dir / "official_start_attempt_{:02d}.log".format(attempt)).write_text(
                output, encoding="utf-8"
            )
            if returncode == 0:
                environment_started = True
                break
            start_failures.append(
                "attempt {} {}: {}".format(
                    attempt,
                    "timed out" if returncode is None else "exited {}".format(returncode),
                    output[-2000:],
                )
            )
            # A timed-out shell can leave Gazebo/PX4 descendants behind even
            # after subprocess.run kills its immediate child.  The official
            # deploy stop is idempotent and must close every failed cold-start
            # attempt before the next one begins.
            cleanup_ok = False
            try:
                cleanup = _run(
                    (str(deploy), "stop"),
                    cwd=deploy.parent,
                    timeout=90.0,
                    check=False,
                )
                cleanup_output = cleanup.stdout
                cleanup_ok = cleanup.returncode == 0
                if cleanup.returncode != 0:
                    start_failures.append(
                        "attempt {} cleanup exited {}: {}".format(
                            attempt, cleanup.returncode, cleanup_output[-2000:]
                        )
                    )
            except subprocess.TimeoutExpired as exc:
                cleanup_output = _timeout_output(exc)
                cleanup_output += "\nofficial cleanup exceeded its 90s wall-time bound\n"
                start_failures.append(
                    "attempt {} cleanup timed out: {}".format(
                        attempt, cleanup_output[-2000:]
                    )
                )
            (round_dir / "official_cleanup_attempt_{:02d}.log".format(attempt)).write_text(
                cleanup_output, encoding="utf-8"
            )
            if not cleanup_ok:
                start_failures.append(
                    "retry refused because the preceding simulator cleanup is uncertain"
                )
                break
            time.sleep(2.0)
        if not environment_started:
            raise CampaignError(
                "official simulation failed three bounded cold starts\n"
                + "\n".join(start_failures)
            )
        launch_stream = (round_dir / "team_launch.log").open("wb")
        launch_process = subprocess.Popen(
            (
                "roslaunch", "zhihang_single_uav", "single_uav_qualification_system.launch",
                "enable_watchdog:=true", "watchdog_authorization:=GUARD_STANDARD_VTOL_0",
                "enable_control:=true", "allow_arm:=true",
                "control_authorization:=ARM_STANDARD_VTOL_0",
                "record_inference_images:=true",
                "development_authorization:=RECORD_DEVELOPMENT_ONLY",
            ),
            cwd=str(workspace), stdout=launch_stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        if not _wait_until(lambda: _mission_state(workspace) in ("WAIT_READY",), 180.0, 2.0):
            raise CampaignError("single-UAV stack did not reach WAIT_READY")
        bag_stream = (round_dir / "rosbag.log").open("wb")
        bag_process = subprocess.Popen(
            ("rosbag", "record", "--lz4", "--split", "--size=1024", "-O", str(round_dir / "team_qualification")) + TEAM_TOPICS,
            cwd=str(workspace), stdout=bag_stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        mission_start_attempted = True
        _start_mission(workspace)
        deadline = time.monotonic() + mission_timeout_sec
        observed: List[str] = []
        while time.monotonic() < deadline:
            state = _mission_state(workspace)
            if state and (not observed or state != observed[-1]):
                observed.append(state)
            if state == "COMPLETE":
                break
            if state in ("ABORTED", "EMERGENCY_LAND", "FAILSAFE_LATCHED"):
                raise CampaignError("mission entered fault state {}".format(state))
            if launch_process.poll() is not None:
                raise CampaignError("team launch exited during flight")
            if bag_process.poll() is not None:
                _best_effort_return_home(
                    workspace, round_dir / "return_after_bag_failure.log"
                )
                returned_for_failure = True
                raise CampaignError("development rosbag recorder exited during flight")
            if _free_gib(workspace) < 8.0:
                _best_effort_return_home(
                    workspace, round_dir / "return_after_disk_floor.log"
                )
                returned_for_failure = True
                raise CampaignError("free disk fell below the 8 GiB airborne floor")
            time.sleep(1.0)
        else:
            _best_effort_return_home(
                workspace, round_dir / "return_after_mission_timeout.log"
            )
            returned_for_failure = True
            raise CampaignError("mission exceeded bounded qualification timeout")
        if not _wait_continuous_ground(
            workspace,
            180.0,
            require_terminal=True,
        ):
            raise CampaignError(
                "COMPLETE lacked three continuous seconds of fresh terminal, "
                "ARM-closed, ON_GROUND/disarmed evidence"
            )
        _stop_child(bag_process)
        bag_process = None
        flight_dir = _newest_flight_dir(workspace / "output/flight_qualification", started_wall)
        verdict = _run(
            ("python3", "src/zhihang_single_uav/scripts/analyze_flight_qualification.py", str(flight_dir)),
            cwd=workspace, timeout=30, check=False,
        )
        (round_dir / "qualification.json").write_text(verdict.stdout, encoding="utf-8")
        if verdict.returncode != 0:
            raise CampaignError("qualification evaluator rejected flight: " + verdict.stdout)
        bags = sorted(round_dir.glob("team_qualification*.bag"))
        if not bags:
            raise CampaignError("rosbag produced no evidence file")
        return {
            "round": index,
            "passed": True,
            "flight_dir": str(flight_dir),
            "states": observed,
            "bags": [{"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size} for path in bags],
            "returned_for_recorder_failure": returned_for_failure,
        }
    finally:
        # Team control is created only after an official start returns zero.
        # A nonzero or timed-out start therefore needs no flight recovery, but
        # still receives an explicit final deploy stop because its descendant
        # PX4/Gazebo processes may have outlived the shell.
        grounded = not environment_started
        if environment_started:
            grounded = _wait_continuous_ground(
                workspace,
                # GUI bag evidence measured a 5.02 s worst State interval.
                # Twelve seconds covers the initial phase, a second live State
                # sample, and the three-second continuous proof window.
                12.0,
                require_terminal=mission_start_attempted,
            )
            if not grounded:
                _best_effort_return_home(
                    workspace, round_dir / "return_during_final_recovery.log"
                )
                grounded = _wait_continuous_ground(
                    workspace,
                    180.0,
                    require_terminal=mission_start_attempted,
                )
        # The evidence recorder is not part of the control chain and is safe to
        # stop to protect the disk.  The mission/watchdog and official stack,
        # however, must stay alive whenever fresh ON_GROUND + disarmed evidence
        # cannot be obtained.  This is intentionally fail-open for aircraft
        # safety and fail-closed for qualification.
        _stop_child(bag_process)
        if bag_stream is not None:
            bag_stream.close()
        if grounded:
            _stop_child(launch_process)
            if launch_stream is not None:
                launch_stream.close()
            if environment_started or official_start_attempted:
                try:
                    stopped = _run(
                        (str(deploy), "stop"),
                        cwd=deploy.parent,
                        timeout=90.0,
                        check=False,
                    )
                    if stopped.returncode != 0:
                        marker = round_dir / "OFFICIAL_CLEANUP_UNCERTAIN.txt"
                        marker.write_text(
                            "Final deploy stop exited {}.\n{}".format(
                                stopped.returncode, stopped.stdout
                            ),
                            encoding="utf-8",
                        )
                        raise CampaignError(
                            "final official cleanup was rejected; inspect {}".format(
                                marker
                            )
                        )
                except subprocess.TimeoutExpired as exc:
                    marker = round_dir / "OFFICIAL_CLEANUP_UNCERTAIN.txt"
                    marker.write_text(
                        "Final deploy stop exceeded its 90s bound.\n{}".format(
                            _timeout_output(exc)
                        ),
                        encoding="utf-8",
                    )
                    raise CampaignError(
                        "final official cleanup timed out; inspect {}".format(marker)
                    )
        else:
            marker = round_dir / "AIRBORNE_STACK_PRESERVED.txt"
            marker.write_text(
                "Three continuous seconds of fresh connected + disarmed + ON_GROUND "
                "evidence were not obtained.\n"
                "After a mission-start attempt, terminal COMPLETE/ABORTED and "
                "arm_transaction_pending=false are also mandatory.\n"
                "The team mission/watchdog launch and official simulator were deliberately left running.\n"
                "Inspect the vehicle and land it before any cleanup command.\n",
                encoding="utf-8",
            )
            print(
                "CRITICAL: aircraft ground state is unconfirmed; team stack and simulator remain running: {}".format(marker),
                file=sys.stderr,
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mission-timeout-sec", type=float, default=1200.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    deploy = workspace.parent / "deploy_zhihang.sh"
    if args.repeat < 1 or args.repeat > 10:
        raise SystemExit("--repeat must be in [1, 10]")
    if not math.isfinite(args.mission_timeout_sec) or args.mission_timeout_sec <= 0.0:
        raise SystemExit("--mission-timeout-sec must be positive and finite")
    if not deploy.is_file():
        raise SystemExit("deploy_zhihang.sh is missing")
    status = _run(("git", "status", "--porcelain"), cwd=workspace).stdout.strip()
    if status:
        raise SystemExit("qualification requires a clean Git worktree")
    if _free_gib(workspace) < 12.0:
        raise SystemExit("qualification requires at least 12 GiB free")
    if args.dry_run:
        print(json.dumps({"ready": True, "repeat": args.repeat, "gui": not args.headless, "free_gib": _free_gib(workspace)}, sort_keys=True))
        return 0
    campaign_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    campaign_dir = workspace / "output/qualification_campaigns" / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "campaign_id": campaign_id, "git_commit": _run(("git", "rev-parse", "HEAD"), cwd=workspace).stdout.strip(), "rounds": []}
    try:
        for index in range(1, args.repeat + 1):
            report["rounds"].append(run_round(
                workspace, deploy, campaign_dir, index, gui=not args.headless,
                mission_timeout_sec=args.mission_timeout_sec,
            ))
        report["passed"] = len(report["rounds"]) == args.repeat
    except Exception as exc:
        report["passed"] = False
        report["error"] = str(exc)
    (campaign_dir / "campaign_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
