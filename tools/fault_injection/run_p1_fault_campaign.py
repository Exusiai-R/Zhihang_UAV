#!/usr/bin/env python3
"""Run the authorized P1 single-UAV fault campaign against an existing sim.

The script never starts, stops, or edits the official simulation.  It owns one
team roslaunch process group per case.  That process group is only stopped after
fresh ON_GROUND and disarmed evidence; otherwise the mission/watchdog stack is
intentionally left running for recovery and operator inspection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from fault_campaign_core import (
    FaultCase,
    VehicleSnapshot,
    atomic_write_json,
    authorize,
    case_contract,
    cleanup_permitted,
    kill_target,
    require_cleanup_safe,
    select_cases,
    validate_output_directory,
)


MODEL_SHA256 = "82bdf80ce6744205f6b7316ba2709c7e5a9a24d5bb722d5cca4f89e1a3c1f42b"
CONTROL_TOPIC = "/xtdrone/standard_vtol_0/cmd_pose_enu"
MISSION_NODE = "/zhihang_single_uav"
WATCHDOG_NODE = "/zhihang_single_uav_safety_watchdog"
TEAM_NODES = frozenset(
    (
        MISSION_NODE,
        WATCHDOG_NODE,
        "/zhihang_single_uav_interface_probe",
        "/perception_runtime_uav0",
        "/target_localizer_uav0",
        "/target_fusion_uav0",
        "/zhihang_pipeline_health_uav0",
        "/zhihang_uav0_inference_frame_recorder",
    )
)
REQUIRED_TEAM_NODES = frozenset(
    (
        MISSION_NODE,
        WATCHDOG_NODE,
        "/perception_runtime_uav0",
        "/target_localizer_uav0",
        "/target_fusion_uav0",
        "/zhihang_pipeline_health_uav0",
    )
)
XTDRONE_CONTROL_TOPICS = tuple(
    "/xtdrone/standard_vtol_0/{}".format(suffix)
    for suffix in (
        "cmd",
        "cmd_vel_flu",
        "cmd_vel_enu",
        "cmd_pose_flu",
        "cmd_pose_enu",
        "cmd_accel_flu",
        "cmd_accel_enu",
    )
)


class CampaignError(RuntimeError):
    pass


def _run(
    command: Sequence[str], cwd: Path, *, timeout: float = 20.0, check: bool = True
) -> subprocess.CompletedProcess:
    result = subprocess.run(
        tuple(str(item) for item in command),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        timeout=timeout,
        check=False,
    )
    if check and result.returncode != 0:
        raise CampaignError(
            "command failed ({}): {}".format(" ".join(command), result.stdout.strip())
        )
    return result


def _free_gib(path: Path) -> float:
    values = os.statvfs(str(path))
    return values.f_bavail * values.f_frsize / float(1024 ** 3)


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EvidenceLog:
    def __init__(self, report_path: Path, report: Dict[str, object]) -> None:
        self.report_path = report_path
        self.report = report
        self.lock = threading.Lock()

    def event(self, event: str, **details: object) -> None:
        row = {
            "event": event,
            "wall_time_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_time": time.monotonic(),
        }
        row.update(details)
        with self.lock:
            events = self.report.setdefault("events", [])
            assert isinstance(events, list)
            events.append(row)
            atomic_write_json(self.report_path, self.report)
        print(json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)

    def update(self, **values: object) -> None:
        with self.lock:
            self.report.update(values)
            atomic_write_json(self.report_path, self.report)


class RosEvidence:
    def __init__(self, rospy, messages) -> None:
        self.rospy = rospy
        State, ExtendedState, PoseStamped, Bool, String = messages
        self.lock = threading.RLock()
        self.state = None
        self.state_at = float("-inf")
        self.extended = None
        self.extended_at = float("-inf")
        self.pose = None
        self.pose_at = float("-inf")
        self.pipeline_ready: Optional[bool] = None
        self.pipeline_at = float("-inf")
        self.mission_status: Dict[str, object] = {}
        self.mission_status_at = float("-inf")
        self.mission_states: List[str] = []
        self.watchdog_status: Dict[str, object] = {}
        self.watchdog_status_at = float("-inf")
        self.watchdog_phases: List[str] = []
        self.watchdog_tripped = False

        rospy.Subscriber(
            "/standard_vtol_0/mavros/state", State, self._state_cb, queue_size=1
        )
        rospy.Subscriber(
            "/standard_vtol_0/mavros/extended_state",
            ExtendedState,
            self._extended_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            "/standard_vtol_0/mavros/local_position/pose",
            PoseStamped,
            self._pose_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            "/team/perception/uav0/pipeline_ready",
            Bool,
            self._pipeline_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            "/team/single_uav/status", String, self._mission_status_cb, queue_size=1
        )
        rospy.Subscriber(
            "/team/single_uav/mission_state",
            String,
            self._mission_state_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/team/single_uav/watchdog/status",
            String,
            self._watchdog_status_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/team/single_uav/watchdog/tripped",
            Bool,
            self._watchdog_tripped_cb,
            queue_size=1,
        )

    def _state_cb(self, message) -> None:
        with self.lock:
            self.state = message
            self.state_at = time.monotonic()

    def _extended_cb(self, message) -> None:
        with self.lock:
            self.extended = message
            self.extended_at = time.monotonic()

    def _pose_cb(self, message) -> None:
        with self.lock:
            self.pose = message
            self.pose_at = time.monotonic()

    def _pipeline_cb(self, message) -> None:
        with self.lock:
            self.pipeline_ready = bool(message.data)
            self.pipeline_at = time.monotonic()

    def _mission_status_cb(self, message) -> None:
        try:
            payload = json.loads(message.data)
        except (TypeError, ValueError):
            payload = {}
        with self.lock:
            self.mission_status = payload if isinstance(payload, dict) else {}
            self.mission_status_at = time.monotonic()

    def _mission_state_cb(self, message) -> None:
        value = str(message.data).strip()
        with self.lock:
            if value and (not self.mission_states or value != self.mission_states[-1]):
                self.mission_states.append(value)

    def _watchdog_status_cb(self, message) -> None:
        try:
            payload = json.loads(message.data)
        except (TypeError, ValueError):
            payload = {}
        with self.lock:
            self.watchdog_status = payload if isinstance(payload, dict) else {}
            self.watchdog_status_at = time.monotonic()
            phase = str(self.watchdog_status.get("phase", ""))
            if phase and (not self.watchdog_phases or phase != self.watchdog_phases[-1]):
                self.watchdog_phases.append(phase)

    def _watchdog_tripped_cb(self, message) -> None:
        with self.lock:
            self.watchdog_tripped = self.watchdog_tripped or bool(message.data)

    def reset_team_evidence(self) -> None:
        with self.lock:
            self.pipeline_ready = None
            self.pipeline_at = float("-inf")
            self.mission_status = {}
            self.mission_status_at = float("-inf")
            self.mission_states = []
            self.watchdog_status = {}
            self.watchdog_status_at = float("-inf")
            self.watchdog_phases = []
            self.watchdog_tripped = False

    def snapshot(self) -> VehicleSnapshot:
        now = time.monotonic()
        with self.lock:
            position = None if self.pose is None else self.pose.pose.position
            return VehicleSnapshot(
                connected=None if self.state is None else bool(self.state.connected),
                armed=None if self.state is None else bool(self.state.armed),
                landed_state=(
                    None if self.extended is None else int(self.extended.landed_state)
                ),
                state_age_sec=now - self.state_at,
                extended_state_age_sec=now - self.extended_at,
                pose_age_sec=now - self.pose_at,
                x=None if position is None else float(position.x),
                y=None if position is None else float(position.y),
                z=None if position is None else float(position.z),
            )

    def team_ready(self, since: float) -> bool:
        now = time.monotonic()
        with self.lock:
            return bool(
                self.pipeline_ready is True
                and self.pipeline_at >= since
                and self.mission_status_at >= since
                and now - self.mission_status_at <= 2.5
                and self.mission_status.get("state") == "WAIT_READY"
                and self.mission_status.get("preflight_ready") is True
                and self.watchdog_status_at >= since
                and now - self.watchdog_status_at <= 2.5
                and self.watchdog_status.get("authorized") is True
                and self.watchdog_status.get("ready") is True
            )

    def pipeline_failed(self, since: float) -> bool:
        with self.lock:
            return bool(
                self.pipeline_at >= since
                and self.pipeline_ready is False
                and self.mission_status_at >= since
                and self.mission_status.get("preflight_ready") is False
            )

    def competitor_detected(self, since: float) -> bool:
        with self.lock:
            detail = str(self.mission_status.get("interface_detail", ""))
            return bool(
                self.mission_status_at >= since
                and self.mission_status.get("preflight_ready") is False
                and "competing XTDrone control publisher" in detail
            )

    def mission_state(self) -> str:
        with self.lock:
            return self.mission_states[-1] if self.mission_states else ""

    def observed_states(self) -> Tuple[str, ...]:
        with self.lock:
            return tuple(self.mission_states)

    def observed_watchdog_phases(self) -> Tuple[str, ...]:
        with self.lock:
            return tuple(self.watchdog_phases)


class TeamStack:
    def __init__(self, workspace: Path, case_dir: Path, evidence: EvidenceLog) -> None:
        self.workspace = workspace
        self.case_dir = case_dir
        self.evidence = evidence
        self.process: Optional[subprocess.Popen] = None
        self.stream = None

    def start(self) -> float:
        if self.process is not None:
            raise CampaignError("team stack was already started")
        ros_home = self.case_dir / "ros_home"
        ros_home.mkdir(parents=True, exist_ok=False)
        self.stream = (self.case_dir / "team_launch.log").open("wb")
        environment = os.environ.copy()
        environment["ROS_HOME"] = str(ros_home)
        command = (
            "roslaunch",
            "zhihang_single_uav",
            "single_uav_qualification_system.launch",
            "enable_watchdog:=true",
            "watchdog_authorization:=GUARD_STANDARD_VTOL_0",
            "enable_control:=true",
            "allow_arm:=true",
            "control_authorization:=ARM_STANDARD_VTOL_0",
            "record_inference_images:=false",
        )
        self.process = subprocess.Popen(
            command,
            cwd=str(self.workspace),
            env=environment,
            stdout=self.stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        self.evidence.event("team_stack_started", pid=self.process.pid)
        return started

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop_grounded(self, snapshot: VehicleSnapshot) -> None:
        require_cleanup_safe(snapshot)
        process = self.process
        if process is None or process.poll() is not None:
            self._close_stream()
            return
        for sig, timeout in (
            (signal.SIGINT, 20.0),
            (signal.SIGTERM, 10.0),
            (signal.SIGKILL, 5.0),
        ):
            if process.poll() is not None:
                break
            os.killpg(process.pid, sig)
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
        if process.poll() is None:
            raise CampaignError("grounded team process group did not terminate")
        self.evidence.event("team_stack_stopped", returncode=process.returncode)
        self._close_stream()

    def leave_running(self, reason: str) -> None:
        self.evidence.event(
            "team_stack_intentionally_left_running",
            critical=True,
            pid=None if self.process is None else self.process.pid,
            reason=reason,
        )
        self._close_stream()

    def _close_stream(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class CampaignRuntime:
    def __init__(
        self,
        workspace: Path,
        output_dir: Path,
        log: EvidenceLog,
        startup_timeout: float,
        flight_timeout: float,
        recovery_timeout: float,
    ) -> None:
        import rosgraph
        import rosnode
        import rospy
        from geometry_msgs.msg import Pose
        from geometry_msgs.msg import PoseStamped
        from mavros_msgs.msg import ExtendedState, State
        from std_msgs.msg import Bool, String
        from std_srvs.srv import Trigger

        self.rosgraph = rosgraph
        self.rosnode = rosnode
        self.rospy = rospy
        self.Pose = Pose
        self.Trigger = Trigger
        self.workspace = workspace
        self.output_dir = output_dir
        self.log = log
        self.startup_timeout = startup_timeout
        self.flight_timeout = flight_timeout
        self.recovery_timeout = recovery_timeout
        rospy.init_node("zhihang_p1_fault_campaign", anonymous=False, disable_signals=True)
        self.monitor = RosEvidence(
            rospy, (State, ExtendedState, PoseStamped, Bool, String)
        )
        self.home_xy: Optional[Tuple[float, float]] = None

    def wait(self, predicate, timeout: float, description: str, stack=None) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                self.log.event("condition_met", condition=description)
                return
            if stack is not None and not stack.alive():
                raise CampaignError(
                    "team roslaunch exited while waiting for {}".format(description)
                )
            time.sleep(0.2)
        raise CampaignError("timed out waiting for {}".format(description))

    def graph_publishers(self) -> Mapping[str, Sequence[str]]:
        publishers, _subscribers, _services = self.rosgraph.Master(
            self.rospy.get_name()
        ).getSystemState()
        return {str(topic): tuple(nodes) for topic, nodes in publishers}

    def preflight(self) -> str:
        if self.rospy.get_param("/use_sim_time", False) is not True:
            raise CampaignError("/use_sim_time must be true")
        first = self.rospy.Time.now().to_sec()
        self.wait(
            lambda: self.rospy.Time.now().to_sec() > first,
            10.0,
            "advancing ROS simulation clock",
        )
        self.wait(
            lambda: self.monitor.snapshot().cleanup_safe(),
            30.0,
            "fresh connected, disarmed and ON_GROUND uav0",
        )
        snapshot = self.monitor.snapshot()
        if snapshot.x is None or snapshot.y is None:
            raise CampaignError("fresh local pose is required")
        self.home_xy = (snapshot.x, snapshot.y)
        existing = TEAM_NODES.intersection(self.rosnode.get_node_names())
        if existing:
            raise CampaignError(
                "stale team nodes must be cleaned before campaign: {}".format(
                    ",".join(sorted(existing))
                )
            )
        publishers = self.graph_publishers()
        conflicts = {
            topic: nodes
            for topic in XTDRONE_CONTROL_TOPICS
            if (nodes := publishers.get(topic, ()))
        }
        if conflicts:
            raise CampaignError(
                "unexpected XTDrone control publishers exist before campaign: {}".format(
                    conflicts
                )
            )
        raw_owners = tuple(
            publishers.get("/standard_vtol_0/mavros/setpoint_raw/local", ())
        )
        if raw_owners != ("/standard_vtol_0_communication",):
            raise CampaignError(
                "unexpected raw-local setpoint ownership: {}".format(raw_owners)
            )
        current_run = self.workspace / "output/simulation/.runtime/current_run"
        if not current_run.is_file():
            raise CampaignError("official simulation was not started by deploy_zhihang.sh")
        run_dir = Path(current_run.read_text(encoding="utf-8").strip()).resolve()
        if not run_dir.is_dir():
            raise CampaignError("managed official simulation run directory is missing")
        self.log.event("ros_preflight_passed", simulation_run=str(run_dir))
        return run_dir.name

    def start_stack(self, case_dir: Path) -> TeamStack:
        self.monitor.reset_team_evidence()
        stack = TeamStack(self.workspace, case_dir, self.log)
        started = stack.start()
        self.wait(
            lambda: REQUIRED_TEAM_NODES.issubset(self.rosnode.get_node_names()),
            self.startup_timeout,
            "all required team nodes",
            stack,
        )
        self.wait(
            lambda: self.monitor.team_ready(started),
            self.startup_timeout,
            "stable perception, watchdog and mission preflight",
            stack,
        )
        return stack

    def terminate_case_node(self, case: FaultCase) -> float:
        node = kill_target(case)
        successful, failed = self.rosnode.kill_nodes((node,))
        if node not in successful or failed:
            raise CampaignError(
                "authorized node termination failed: success={} failed={}".format(
                    successful, failed
                )
            )
        killed_at = time.monotonic()
        self.wait(
            lambda: node not in self.rosnode.get_node_names(),
            15.0,
            "authorized node {} exited".format(node),
        )
        self.log.event("authorized_node_terminated", case=case.value, node=node)
        return killed_at

    def call_start(self, expected_success: bool):
        self.rospy.wait_for_service("/team/single_uav/start", timeout=10.0)
        response = self.rospy.ServiceProxy(
            "/team/single_uav/start", self.Trigger
        )()
        self.log.event(
            "mission_start_response",
            success=bool(response.success),
            message=str(response.message),
        )
        if bool(response.success) is not expected_success:
            raise CampaignError(
                "mission start success={} but expected {}: {}".format(
                    response.success, expected_success, response.message
                )
            )
        return response

    def wait_grounded_acceptance(self, stack: TeamStack) -> VehicleSnapshot:
        assert self.home_xy is not None
        deadline = time.monotonic() + self.recovery_timeout
        stable_since: Optional[float] = None
        latest = self.monitor.snapshot()
        while time.monotonic() < deadline:
            latest = self.monitor.snapshot()
            accepted = latest.cleanup_safe() and latest.within_horizontal_radius(
                self.home_xy, 100.0
            )
            if accepted:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= 3.0:
                    self.log.event(
                        "condition_met",
                        condition="continuous 3 s ON_GROUND, disarmed and within 100 m",
                    )
                    return latest
            else:
                stable_since = None
            if not stack.alive():
                raise CampaignError(
                    "team roslaunch exited before stable grounded acceptance"
                )
            time.sleep(0.2)
        raise CampaignError(
            "timed out waiting for continuous grounded acceptance; last snapshot={}".format(
                latest
            )
        )

    def run_case(self, case: FaultCase, case_dir: Path) -> Mapping[str, object]:
        case_dir.mkdir(parents=True, exist_ok=False)
        stack: Optional[TeamStack] = None
        competitor = None
        control_committed = False
        recovery_verified = False
        started_at = time.monotonic()
        try:
            stack = self.start_stack(case_dir)
            if case == FaultCase.GROUND_PERCEPTION_MISSING:
                killed_at = self.terminate_case_node(case)
                self.wait(
                    lambda: self.monitor.pipeline_failed(killed_at),
                    30.0,
                    "pipeline failure reaches grounded preflight gate",
                    stack,
                )
                self.call_start(False)

            elif case == FaultCase.GROUND_COMPETING_SETPOINT:
                competitor = self.rospy.Publisher(
                    CONTROL_TOPIC, self.Pose, queue_size=1
                )
                registered_at = time.monotonic()
                self.wait(
                    lambda: self.rospy.get_name()
                    in self.graph_publishers().get(CONTROL_TOPIC, ()),
                    10.0,
                    "non-publishing competing setpoint registration",
                    stack,
                )
                self.wait(
                    lambda: self.monitor.competitor_detected(registered_at),
                    30.0,
                    "competing setpoint reaches interface gate",
                    stack,
                )
                self.call_start(False)

            elif case in (
                FaultCase.AIR_PERCEPTION_EXIT,
                FaultCase.AIR_MISSION_EXIT,
            ):
                self.call_start(True)
                # Once accepted, a delayed ARM command can race a superficially
                # grounded telemetry sample.  Never tear down safety coverage
                # until a later continuous recovery proof is complete.
                control_committed = True
                self.wait(
                    lambda: self.monitor.mission_state() == "MISSION"
                    and self.monitor.snapshot().airborne(),
                    self.flight_timeout,
                    "armed IN_AIR vehicle in MISSION",
                    stack,
                )
                self.terminate_case_node(case)
                if case == FaultCase.AIR_PERCEPTION_EXIT:
                    self.wait(
                        lambda: "RETURNING" in self.monitor.observed_states(),
                        30.0,
                        "perception loss triggers RETURNING",
                        stack,
                    )
                    self.wait(
                        lambda: "LANDING" in self.monitor.observed_states(),
                        self.recovery_timeout,
                        "perception recovery path reaches LANDING",
                        stack,
                    )
                    self.wait(
                        lambda: self.monitor.mission_state() == "COMPLETE",
                        self.recovery_timeout,
                        "perception recovery path reaches COMPLETE",
                        stack,
                    )
                else:
                    self.wait(
                        lambda: self.monitor.watchdog_tripped,
                        10.0,
                        "watchdog trip after mission exit",
                        stack,
                    )
                    self.wait(
                        lambda: "TRIPPED_LOITER"
                        in self.monitor.observed_watchdog_phases(),
                        10.0,
                        "watchdog LOITER phase",
                        stack,
                    )
                    self.wait(
                        lambda: "TRIPPED_LAND"
                        in self.monitor.observed_watchdog_phases(),
                        20.0,
                        "watchdog LAND phase",
                        stack,
                    )
            else:
                raise CampaignError("unimplemented case {}".format(case.value))

            if competitor is not None:
                competitor.unregister()
                competitor = None
            final_snapshot = self.wait_grounded_acceptance(stack)
            recovery_verified = True
            states = self.monitor.observed_states()
            phases = self.monitor.observed_watchdog_phases()
            stack.stop_grounded(final_snapshot)
            self.wait(
                lambda: not TEAM_NODES.intersection(self.rosnode.get_node_names()),
                30.0,
                "team nodes removed after grounded cleanup",
            )
            return {
                "case": case.value,
                "passed": True,
                "duration_sec": time.monotonic() - started_at,
                "contract": case_contract(case),
                "mission_states": list(states),
                "watchdog_phases": list(phases),
                "final": {
                    "connected": final_snapshot.connected,
                    "armed": final_snapshot.armed,
                    "landed_state": final_snapshot.landed_state,
                    "x": final_snapshot.x,
                    "y": final_snapshot.y,
                    "z": final_snapshot.z,
                },
            }
        except BaseException as exc:
            if competitor is not None:
                competitor.unregister()
            if stack is not None:
                snapshot = self.monitor.snapshot()
                if cleanup_permitted(
                    snapshot,
                    control_committed=control_committed,
                    recovery_verified=recovery_verified,
                ):
                    try:
                        stack.stop_grounded(snapshot)
                    except Exception as cleanup_exc:
                        self.log.event(
                            "grounded_cleanup_failed",
                            case=case.value,
                            error=str(cleanup_exc),
                        )
                else:
                    stack.leave_running(
                        "{}; cleanup blocked because aircraft is airborne or telemetry is stale".format(
                            exc
                        )
                    )
            raise


def _positive_finite(value: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise argparse.ArgumentTypeError("value must be positive and finite")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Authorized P1 team-node fault campaign; no official process control"
    )
    parser.add_argument(
        "--case",
        required=True,
        choices=[case.value for case in FaultCase] + ["all"],
    )
    parser.add_argument("--authorization", default="")
    parser.add_argument("--airborne-authorization", default="")
    parser.add_argument("--startup-timeout-sec", type=_positive_finite, default=180.0)
    parser.add_argument("--flight-timeout-sec", type=_positive_finite, default=180.0)
    parser.add_argument("--recovery-timeout-sec", type=_positive_finite, default=360.0)
    parser.add_argument(
        "--output-root",
        default="/home/exusiai/Desktop/zhihang_team_ws/output/fault_campaigns",
    )
    parser.add_argument("--describe", action="store_true")
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    cases = select_cases(args.case)
    if args.describe:
        print(
            json.dumps(
                {case.value: case_contract(case) for case in cases},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    try:
        # This is deliberately the first non-display operation.
        authorize(cases, args.authorization, args.airborne_authorization)
    except Exception as exc:
        print("authorization refused: {}".format(exc), file=sys.stderr)
        return 2

    workspace = Path(__file__).resolve().parents[2]
    allowed_output = workspace / "output"
    output_root = validate_output_directory(Path(args.output_root), allowed_output)
    if _free_gib(workspace) < 12.0:
        print("fault campaign requires at least 12 GiB free", file=sys.stderr)
        return 2
    git_status = _run(("git", "status", "--porcelain"), workspace).stdout.strip()
    if git_status:
        print("fault campaign requires a clean Git worktree", file=sys.stderr)
        return 2
    model = workspace / "train_result/models/yolo26n_best_fp32_960.onnx"
    if not model.is_file() or _sha256(model) != MODEL_SHA256:
        print("qualified perception model is missing or has the wrong SHA256", file=sys.stderr)
        return 2

    campaign_id = "{}_{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), os.getpid()
    )
    campaign_dir = output_root / campaign_id
    campaign_dir.mkdir(parents=True, exist_ok=False)
    report_path = campaign_dir / "campaign_report.json"
    commit = _run(("git", "rev-parse", "HEAD"), workspace).stdout.strip()
    report: Dict[str, object] = {
        "schema_version": 1,
        "campaign_id": campaign_id,
        "git_commit": commit,
        "cases_requested": [case.value for case in cases],
        "authorization_validated": True,
        "airborne_authorization_validated": any(
            case.value.startswith("air-") for case in cases
        ),
        "official_files_modified": False,
        "results": [],
        "events": [],
        "passed": False,
    }
    log = EvidenceLog(report_path, report)
    log.update(started_utc=datetime.now(timezone.utc).isoformat())

    runtime = None
    exit_code = 2
    try:
        runtime = CampaignRuntime(
            workspace,
            campaign_dir,
            log,
            args.startup_timeout_sec,
            args.flight_timeout_sec,
            args.recovery_timeout_sec,
        )
        simulation_run_id = runtime.preflight()
        log.update(simulation_run_id=simulation_run_id)
        results = report["results"]
        assert isinstance(results, list)
        for index, case in enumerate(cases, 1):
            log.event("case_started", case=case.value, index=index)
            result = runtime.run_case(
                case, campaign_dir / "{:02d}_{}".format(index, case.value)
            )
            results.append(dict(result))
            log.event("case_passed", case=case.value)
            log.update(results=results)
        log.update(
            passed=len(results) == len(cases),
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
        exit_code = 0
    except (KeyboardInterrupt, Exception) as exc:
        log.event("campaign_failed", critical=True, error=str(exc))
        log.update(
            passed=False,
            error=str(exc),
            completed_utc=datetime.now(timezone.utc).isoformat(),
        )
    finally:
        if runtime is not None:
            runtime.rospy.signal_shutdown("P1 fault campaign finished")

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
