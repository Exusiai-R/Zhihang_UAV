import importlib.util
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from contextlib import redirect_stdout


WORKSPACE = Path(__file__).resolve().parents[3]
RUNNER_PATH = WORKSPACE / "scripts/run_three_uav_p2_campaign.py"
SPEC = importlib.util.spec_from_file_location("p2_campaign_runner_under_test", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


class P2CampaignRunnerTest(unittest.TestCase):
    def test_team_stack_selects_exactly_requested_perception_backend(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "ManagedProcess", return_value=SimpleNamespace()
        ) as managed:
            RUNNER._start_team_stack(
                Path(temporary),
                Path("/tmp/model.onnx"),
                perception_backend="remote",
                remote_server_url="http://192.168.52.1:8765",
                require_clean_git_for_control=False,
            )
        command = tuple(str(item) for item in managed.call_args.args[1])
        self.assertIn("perception_backend:=remote", command)
        self.assertIn(
            "remote_server_url:=http://192.168.52.1:8765", command
        )
        self.assertIn("require_clean_git_for_control:=false", command)

    def test_dataset_stack_does_not_gate_flight_on_perception(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "ManagedProcess", return_value=SimpleNamespace()
        ) as managed:
            RUNNER._start_team_stack(
                Path(temporary), Path("/tmp/model.onnx"),
                record_dataset_images=True,
            )
        command = tuple(str(item) for item in managed.call_args.args[1])
        self.assertIn("require_pipeline_health:=false", command)

    def test_remote_preflight_requires_ready_cuda_provider(self):
        class Health:
            ready = True
            provider = "CUDAExecutionProvider"
            model_name = "model.onnx"
            model_sha256 = "a" * 64

        client = mock.Mock()
        client.health.return_value = Health()
        module = SimpleNamespace(RemoteInferenceClient=mock.Mock(return_value=client))
        with mock.patch.object(RUNNER.importlib, "import_module", return_value=module):
            result = RUNNER._verify_remote_backend("http://upper:8765")
        self.assertEqual("CUDAExecutionProvider", result["provider"])

        Health.provider = "CPUExecutionProvider"
        with mock.patch.object(RUNNER.importlib, "import_module", return_value=module):
            with self.assertRaisesRegex(SystemExit, "not using the NVIDIA GPU"):
                RUNNER._verify_remote_backend("http://upper:8765")

    def test_team_evidence_records_raw_velocity_without_truth(self):
        for uav_id in range(3):
            self.assertIn(
                "/standard_vtol_{}/mavros/local_position/velocity_local".format(
                    uav_id
                ),
                RUNNER.TEAM_TOPICS,
            )
        self.assertTrue(set(RUNNER.TEAM_TOPICS).isdisjoint(RUNNER.FORBIDDEN_TEAM_TOPICS))

    @staticmethod
    def _valid_offline_report(run_id="run-1"):
        return {
            "schema_version": RUNNER.OFFLINE_REPORT_SCHEMA_VERSION,
            "passed": True,
            "checks": {
                key: True for key in sorted(RUNNER.OFFLINE_ACCEPTANCE_CHECKS)
            },
            "manifest_run_id": run_id,
            "evidence_sha256": {
                "team_bag": "a" * 64,
                "truth_bag": "b" * 64,
            },
        }

    def test_dry_run_reports_full_and_nonqualification_smoke_modes(self):
        def fake_command(args, **_kwargs):
            command = tuple(str(item) for item in args)
            if command[:3] == ("git", "status", "--porcelain"):
                return subprocess.CompletedProcess(command, 0, "")
            if command[:3] == ("git", "rev-parse", "HEAD"):
                return subprocess.CompletedProcess(command, 0, "a" * 40 + "\n")
            self.fail("unexpected dry-run command: {}".format(command))

        cases = (
            (
                ["runner", "--dry-run"],
                RUNNER.FULL_CAMPAIGN_MODE,
                True,
                None,
            ),
            (
                ["runner", "--dry-run", "--smoke-return-after-sim-sec", "60"],
                RUNNER.SMOKE_CAMPAIGN_MODE,
                False,
                60.0,
            ),
            (
                [
                    "runner", "--dry-run", "--dataset-collection",
                    "--collection-label", "suv_train_01",
                ],
                RUNNER.DATASET_COLLECTION_MODE,
                False,
                None,
            ),
            (
                [
                    "runner", "--dry-run",
                    "--smoke-return-after-sim-sec", "60",
                    "--record-inference-images",
                ],
                RUNNER.SMOKE_CAMPAIGN_MODE,
                False,
                60.0,
            ),
        )
        for argv, expected_mode, eligible, return_sec in cases:
            with self.subTest(mode=expected_mode):
                stream = io.StringIO()
                with mock.patch.object(RUNNER.sys, "argv", argv), mock.patch.object(
                    RUNNER, "_command", side_effect=fake_command
                ), mock.patch.object(
                    RUNNER, "_verify_ros_python_contract"
                ), mock.patch.object(
                    RUNNER,
                    "_verify_remote_backend",
                    return_value={
                        "ready": True,
                        "provider": "CUDAExecutionProvider",
                        "model_name": RUNNER.FINAL_REMOTE_MODEL_NAME,
                        "model_sha256": RUNNER.FINAL_REMOTE_MODEL_SHA256,
                        "server_url": "http://192.168.52.1:8765",
                    },
                ), mock.patch.object(
                    RUNNER, "_sha256", return_value=RUNNER.FINAL_REMOTE_MODEL_SHA256
                ), mock.patch.object(
                    RUNNER, "_free_bytes", return_value=20 * RUNNER.GIB
                ), mock.patch.object(
                    RUNNER.Path, "is_file", return_value=True
                ), redirect_stdout(stream):
                    self.assertEqual(0, RUNNER.main())
                payload = json.loads(stream.getvalue())
                self.assertEqual(expected_mode, payload["campaign_mode"])
                self.assertIs(eligible, payload["qualification_eligible"])
                self.assertEqual(return_sec, payload["smoke_return_after_sim_sec"])
                expects_images = "--record-inference-images" in argv
                if "--dataset-collection" in argv:
                    expects_images = True
                self.assertIs(expects_images, payload["record_inference_images"])
                expected_topic_count = len(RUNNER.TEAM_TOPICS) + (
                    len(RUNNER.DEVELOPMENT_IMAGE_TOPICS) if expects_images else 0)
                if "--dataset-collection" in argv:
                    self.assertTrue(payload["record_dataset_images"])
                    expected_topic_count += len(RUNNER.DATASET_IMAGE_TOPICS)
                else:
                    self.assertFalse(payload["record_dataset_images"])
                self.assertEqual(expected_topic_count, payload["team_topic_count"])
                if "--dataset-collection" in argv:
                    self.assertEqual(18, payload["required_free_gib"])
                    self.assertEqual(16, payload["airborne_reserve_gib"])
                    self.assertEqual("suv_train_01", payload["collection_label"])

    def test_ros_python_contract_fails_before_simulator_start(self):
        missing = ModuleNotFoundError("No module named 'zhihang_fleet_msgs'")
        with mock.patch.object(
            RUNNER.importlib, "import_module", side_effect=missing
        ):
            with self.assertRaisesRegex(SystemExit, "source .*devel/setup.bash"):
                RUNNER._verify_ros_python_contract()

    def test_official_start_retries_with_separate_logs_and_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deploy = root / "deploy_zhihang.sh"
            deploy.write_text("#!/bin/sh\n", encoding="utf-8")
            calls = []
            start_results = iter((1, 2, 0))

            def fake_command(args, **_kwargs):
                command = tuple(str(item) for item in args)
                calls.append(command)
                if command[1] == "start":
                    returncode = next(start_results)
                    return subprocess.CompletedProcess(
                        command, returncode, "start-{}\n".format(returncode)
                    )
                self.assertEqual("stop", command[1])
                return subprocess.CompletedProcess(command, 0, "clean\n")

            attempts = []
            lifecycle = RUNNER.OfficialEnvironmentState()
            with mock.patch.object(RUNNER, "_command", side_effect=fake_command), mock.patch.object(
                RUNNER.time, "sleep", return_value=None
            ), mock.patch.object(
                RUNNER, "_lingering_model_spawn_nodes", return_value=()
            ):
                RUNNER._start_official_environment(
                    deploy,
                    root,
                    headless=True,
                    environment={},
                    attempts=attempts,
                    lifecycle=lifecycle,
                )

            self.assertEqual(3, len(attempts))
            self.assertEqual([1, 2, 0], [row["returncode"] for row in attempts])
            self.assertEqual(2, sum(command[1] == "stop" for command in calls))
            self.assertEqual(3, sum(command[1] == "start" for command in calls))
            self.assertTrue(lifecycle.started)
            self.assertTrue(lifecycle.environment_may_exist)
            self.assertFalse(lifecycle.cleanup_uncertain)
            for index in range(1, 4):
                self.assertTrue(
                    (root / "official_start_attempt_{:02d}.log".format(index)).is_file()
                )
            self.assertTrue((root / "official_start.log").is_file())

    def test_full_official_start_uses_competition_recording_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deploy = root / "deploy_zhihang.sh"
            deploy.write_text("#!/bin/sh\n", encoding="utf-8")

            def fake_command(args, **_kwargs):
                command = tuple(str(item) for item in args)
                self.assertEqual("competition", command[1])
                return subprocess.CompletedProcess(command, 0, "ok\n")

            with mock.patch.object(
                RUNNER, "_command", side_effect=fake_command
            ), mock.patch.object(
                RUNNER, "_lingering_model_spawn_nodes", return_value=()
            ):
                RUNNER._start_official_environment(
                    deploy,
                    root,
                    headless=False,
                    environment={},
                    attempts=[],
                    lifecycle=RUNNER.OfficialEnvironmentState(),
                    record_score_bag=True,
                )

    def test_official_publish_latch_is_scoped_to_allowed_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "ManagedProcess", return_value=SimpleNamespace()
        ) as managed:
            campaign = Path(temporary) / "formal-run"
            RUNNER._start_team_stack(
                campaign,
                Path("/tmp/model.onnx"),
                enable_official_publish=True,
            )
        command = tuple(str(item) for item in managed.call_args.args[1])
        expected = (
            "official_score_latch_path:={}"
            .format(RUNNER.WORKSPACE / "output/score_latches/formal-run.latch")
        )
        self.assertIn(expected, command)

    def test_live_official_score_gate_observes_both_first_messages(self):
        result = subprocess.CompletedProcess(
            ("rostopic", "echo"), 0, "header_timestamp: 123\ncategories: []\n"
        )
        with mock.patch.object(
            RUNNER, "_command", return_value=result
        ) as command, mock.patch.object(RUNNER.time, "sleep"):
            gate = RUNNER._wait_for_live_official_scores(timeout_sec=4.0)
        self.assertTrue(gate["passed"])
        self.assertEqual(2, command.call_count)
        self.assertEqual(
            {
                "/zhihang2026/static_targets/pose",
                "/zhihang2026/dynamic_targets/pose",
            },
            set(gate["topics"]),
        )

    def test_official_start_rejects_lingering_required_spawn_helper(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deploy = root / "deploy_zhihang.sh"
            deploy.write_text("#!/bin/sh\n", encoding="utf-8")
            calls = []

            def fake_command(args, **_kwargs):
                command = tuple(str(item) for item in args)
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, "ok\n")

            spawn_results = iter((
                ("/standard_vtol_0/standard_vtol_0_spawn",),
                (),
            ))
            attempts = []
            lifecycle = RUNNER.OfficialEnvironmentState()
            with mock.patch.object(
                RUNNER, "_command", side_effect=fake_command
            ), mock.patch.object(
                RUNNER.time, "sleep", return_value=None
            ), mock.patch.object(
                RUNNER, "_lingering_model_spawn_nodes", side_effect=spawn_results
            ):
                RUNNER._start_official_environment(
                    deploy,
                    root,
                    headless=True,
                    environment={},
                    attempts=attempts,
                    lifecycle=lifecycle,
                )

            self.assertEqual(2, len(attempts))
            self.assertEqual(125, attempts[0]["returncode"])
            self.assertEqual(
                ["/standard_vtol_0/standard_vtol_0_spawn"],
                attempts[0]["lingering_model_spawn_nodes"],
            )
            self.assertEqual(1, sum(command[1] == "stop" for command in calls))
            self.assertTrue(lifecycle.started)

    def test_spawn_helper_audit_checks_ros_and_operating_system(self):
        results = (
            subprocess.CompletedProcess(
                ("rosnode", "list"),
                0,
                "/standard_vtol_0/standard_vtol_0_spawn\n/rosout\n",
            ),
            subprocess.CompletedProcess(
                ("pgrep", "-af"),
                0,
                "4242 /opt/ros/noetic/lib/gazebo_ros/spawn_model -model standard_vtol_1\n",
            ),
        )
        with mock.patch.object(RUNNER, "_command", side_effect=results):
            lingering = RUNNER._lingering_model_spawn_nodes()
        self.assertEqual(2, len(lingering))
        self.assertTrue(any(item.startswith("rosnode:") for item in lingering))
        self.assertTrue(any(item.startswith("process:4242 ") for item in lingering))

    def test_official_start_stops_after_three_bounded_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deploy = root / "deploy_zhihang.sh"
            deploy.write_text("#!/bin/sh\n", encoding="utf-8")

            def fake_command(args, **_kwargs):
                command = tuple(str(item) for item in args)
                if command[1] == "start":
                    return subprocess.CompletedProcess(command, 7, "failed\n")
                return subprocess.CompletedProcess(command, 0, "clean\n")

            attempts = []
            lifecycle = RUNNER.OfficialEnvironmentState()
            with mock.patch.object(RUNNER, "_command", side_effect=fake_command), mock.patch.object(
                RUNNER.time, "sleep", return_value=None
            ):
                with self.assertRaisesRegex(
                    RUNNER.CampaignError, "failed three bounded cold starts"
                ):
                    RUNNER._start_official_environment(
                        deploy,
                        root,
                        headless=False,
                        environment={},
                        attempts=attempts,
                        lifecycle=lifecycle,
                    )
            self.assertEqual(3, len(attempts))
            self.assertTrue(all(row["cleanup_returncode"] == 0 for row in attempts))
            self.assertFalse(lifecycle.environment_may_exist)
            self.assertFalse(lifecycle.cleanup_uncertain)

    def test_failed_start_cleanup_timeout_retains_uncertain_environment_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deploy = root / "deploy_zhihang.sh"
            deploy.write_text("#!/bin/sh\n", encoding="utf-8")
            lifecycle = RUNNER.OfficialEnvironmentState()

            def fake_command(args, **_kwargs):
                command = tuple(str(item) for item in args)
                if command[1] == "start":
                    return subprocess.CompletedProcess(command, 7, "partial start\n")
                raise subprocess.TimeoutExpired(command, 180.0, output="still stopping\n")

            with mock.patch.object(RUNNER, "_command", side_effect=fake_command):
                with self.assertRaisesRegex(RUNNER.CampaignError, "cleanup timed out"):
                    RUNNER._start_official_environment(
                        deploy,
                        root,
                        headless=False,
                        environment={},
                        attempts=[],
                        lifecycle=lifecycle,
                    )
            self.assertTrue(lifecycle.environment_may_exist)
            self.assertTrue(lifecycle.cleanup_uncertain)
            self.assertTrue(
                (root / "OFFICIAL_ENVIRONMENT_CLEANUP_UNCERTAIN.txt").is_file()
            )

    def test_trigger_rpc_is_wall_bounded_and_requires_explicit_response(self):
        result = subprocess.CompletedProcess(
            ("rosservice", "call", "/team/fleet/start"),
            0,
            'success: true\nmessage: "accepted"\n',
        )
        with mock.patch.object(RUNNER, "_command", return_value=result) as command:
            response = RUNNER._call_trigger("/team/fleet/start", timeout=3.5)
        self.assertTrue(response.success)
        self.assertEqual("accepted", response.message)
        self.assertEqual(3.5, command.call_args.kwargs["timeout"])

        timeout = subprocess.TimeoutExpired(
            ("rosservice", "call", "/team/fleet/start"), 3.5
        )
        with mock.patch.object(RUNNER, "_command", side_effect=timeout):
            with self.assertRaisesRegex(RUNNER.CampaignError, "wall bound"):
                RUNNER._call_trigger("/team/fleet/start", timeout=3.5)

    def test_px4_speed_profile_sets_and_reads_back_all_three_aircraft(self):
        calls = []

        def fake_command(args, **_kwargs):
            command = tuple(str(item) for item in args)
            calls.append(command)
            if any(item.endswith("/pull") for item in command):
                return subprocess.CompletedProcess(
                    command, 0, "success: true\nparam_received: 1100\n"
                )
            parameter = next(
                name for name, _target in (
                    RUNNER.PX4_SPEED_PROFILE + RUNNER.PX4_SPEED_READBACK_PROFILE
                )
                if name in command[-1]
            )
            target = dict(
                RUNNER.PX4_SPEED_PROFILE + RUNNER.PX4_SPEED_READBACK_PROFILE
            )[parameter]
            return subprocess.CompletedProcess(
                command,
                0,
                "success: true\nvalue:\n  integer: 0\n  real: {}\n".format(target),
            )

        with tempfile.TemporaryDirectory() as temporary, mock.patch.object(
            RUNNER, "_command", side_effect=fake_command
        ):
            evidence = RUNNER._configure_px4_speed_profile(Path(temporary))
            saved = json.loads(
                (Path(temporary) / "px4_speed_profile.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(15, len(calls))
        self.assertEqual(3, len(evidence["writes"]))
        self.assertEqual(9, len(evidence["readbacks"]))
        self.assertTrue(saved["verified"])
        self.assertEqual(3, len(evidence["parameter_pulls"]))
        self.assertEqual(
            {0, 1, 2},
            {row["uav_index"] for row in evidence["readbacks"]},
        )
        self.assertEqual(
            {name for name, _target in RUNNER.PX4_SPEED_READBACK_PROFILE},
            {row["parameter"] for row in evidence["readbacks"]},
        )
        self.assertTrue(
            all(
                row["readback"] == row["target"]
                for row in evidence["readbacks"]
            )
        )

    def test_px4_parameter_pull_requires_a_complete_cache(self):
        incomplete = subprocess.CompletedProcess(
            ("rosservice",), 0, "success: true\nparam_received: 12\n"
        )
        with mock.patch.object(RUNNER, "_command", return_value=incomplete):
            with self.assertRaisesRegex(RUNNER.CampaignError, "incomplete"):
                RUNNER._pull_px4_parameters(0)

    def test_px4_parameter_pull_explicitly_forces_a_fresh_download(self):
        complete = subprocess.CompletedProcess(
            ("rosservice",), 0, "success: true\nparam_received: 1100\n"
        )
        with mock.patch.object(RUNNER, "_command", return_value=complete) as command:
            RUNNER._pull_px4_parameters(2)
        self.assertEqual("force_pull: true", command.call_args.args[0][-1])

    def test_px4_speed_profile_rejects_false_or_wrong_readback(self):
        false_reply = subprocess.CompletedProcess(
            ("rosservice",), 0, "success: false\nvalue: {integer: 0, real: 10.0}\n"
        )
        with self.assertRaisesRegex(RUNNER.CampaignError, "rejected parameter"):
            RUNNER._decode_px4_parameter_response(
                false_reply,
                service="/param/set",
                parameter="MPC_XY_CRUISE",
                expected=10.0,
            )

        wrong_reply = subprocess.CompletedProcess(
            ("rosservice",), 0, "success: true\nvalue: {integer: 0, real: 5.0}\n"
        )
        with self.assertRaisesRegex(RUNNER.CampaignError, "expected 10"):
            RUNNER._decode_px4_parameter_response(
                wrong_reply,
                service="/param/get",
                parameter="MPC_XY_CRUISE",
                expected=10.0,
            )

    def test_all_cli_duration_arguments_reject_nan_and_infinity(self):
        defaults = {
            "pilot_wall_sec": 60.0,
            "expected_sim_sec": 7200.0,
            "max_sim_sec": 8400.0,
            "max_wall_sec": 43200.0,
            "recovery_wall_sec": 1800.0,
            "dispatch_ready_stable_wall_sec": 5.0,
            "smoke_return_after_sim_sec": None,
        }
        for name in defaults:
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(name=name, invalid=invalid):
                    values = dict(defaults)
                    values[name] = invalid
                    with self.assertRaisesRegex(SystemExit, "must be finite"):
                        RUNNER._validate_finite_duration_arguments(
                            SimpleNamespace(**values)
                        )

    def test_fleet_monitor_ready_requires_all_three_fresh_mission_statuses(self):
        monitor = object.__new__(RUNNER.FleetMonitor)
        monitor.lock = RUNNER.threading.RLock()
        monitor.progress = SimpleNamespace(
            authorized=True,
            phase="WAITING_READY",
            plan_id=RUNNER.PLAN_ID,
            plan_hash=RUNNER.PLAN_HASH,
            vehicles=[],
        )
        for index in range(3):
            monitor.progress.vehicles.append(
                SimpleNamespace(
                    uav_index=index,
                    connected=True,
                    healthy=True,
                    armed=False,
                    landed=True,
                    transform_ready=True,
                    perception_ready=True,
                    failure_reason="",
                )
            )
        monitor.progress_at = 99.0
        monitor.mission_status = {
            index: {
                "state": "WAIT_READY",
                "preflight_ready": True,
                "preflight_stable_sec": 4.0,
                "arm_transaction_pending": False,
            }
            for index in range(3)
        }
        monitor.mission_status_at = {index: 99.0 for index in range(3)}

        with mock.patch.object(RUNNER.time, "monotonic", return_value=100.0):
            self.assertTrue(monitor.ready())
            monitor.mission_status[1]["preflight_ready"] = False
            self.assertFalse(monitor.ready())
            monitor.mission_status[1]["preflight_ready"] = True
            monitor.mission_status_at[2] = 97.9
            self.assertFalse(monitor.ready())

    def test_continuous_dispatch_gate_resets_on_one_bad_uav_status(self):
        class FakeMonitor:
            def __init__(self):
                self.values = iter((True, True, False, True, True))

            def ready(self):
                return next(self.values)

        class FakeProcess:
            name = "team"

            @staticmethod
            def alive():
                return True

        class RecordingGate:
            stable_since = None
            observed_duration_sec = 5.0

            def __init__(self, _required_sec):
                self.values = []

            def observe(self, ready, _now):
                self.values.append(ready)
                if ready:
                    self.stable_since = 1.0
                else:
                    self.stable_since = None
                return len(self.values) == 5

        gate = RecordingGate(5.0)
        with mock.patch.object(RUNNER, "StableReadinessGate", return_value=gate), mock.patch.object(
            RUNNER.time, "sleep", return_value=None
        ):
            result = RUNNER._wait_continuous_ready(
                FakeMonitor(), 10.0, stable_sec=5.0, processes=(FakeProcess(),)
            )
        self.assertEqual([True, True, False, True, True], gate.values)
        self.assertEqual(1, result["resets"])
        self.assertEqual(4.0, result["mission_preflight_stable_sec"])

    def test_complete_with_failure_latched_is_rejected_before_complete(self):
        progress = SimpleNamespace(
            phase="COMPLETE",
            failure_latched=True,
            reason="late fleet fault",
        )
        with self.assertRaisesRegex(RUNNER.CampaignError, "failure latched"):
            RUNNER._fleet_progress_is_successful_terminal(
                progress,
                mode=RUNNER.FULL_CAMPAIGN_MODE,
                smoke_return_requested=False,
            )

        progress.failure_latched = False
        self.assertTrue(
            RUNNER._fleet_progress_is_successful_terminal(
                progress,
                mode=RUNNER.FULL_CAMPAIGN_MODE,
                smoke_return_requested=False,
            )
        )
        progress.phase = "ACTIVE"
        self.assertFalse(
            RUNNER._fleet_progress_is_successful_terminal(
                progress,
                mode=RUNNER.FULL_CAMPAIGN_MODE,
                smoke_return_requested=False,
            )
        )

    def test_incomplete_route_progress_does_not_block_terminal_score_flow(self):
        progress = SimpleNamespace(
            phase="COMPLETE",
            failure_latched=False,
            reason="all three vehicles landed and disarmed",
            vehicles=(
                SimpleNamespace(uav_index=0, progress_ratio=0.998),
                SimpleNamespace(uav_index=1, progress_ratio=1.0),
                SimpleNamespace(uav_index=2, progress_ratio=0.998),
            ),
        )
        self.assertTrue(
            RUNNER._fleet_progress_is_successful_terminal(
                progress,
                mode=RUNNER.FULL_CAMPAIGN_MODE,
                smoke_return_requested=False,
            )
        )

    def test_offline_acceptance_requires_report_schema_checks_identity_and_hashes(self):
        expected_hashes = {"team_bag": "a" * 64, "truth_bag": "b" * 64}
        with tempfile.TemporaryDirectory() as temporary:
            report_path = Path(temporary) / "report.json"
            valid = self._valid_offline_report()
            RUNNER._atomic_json(report_path, valid)
            accepted = RUNNER._validate_offline_evaluator_result(
                returncode=0,
                report_path=report_path,
                expected_run_id="run-1",
                expected_evidence_sha256=expected_hashes,
            )
            self.assertIs(accepted["passed"], True)

            invalid_cases = []
            payload = dict(valid)
            payload["schema_version"] = 999
            invalid_cases.append(("schema_version", payload))
            payload = dict(valid)
            payload["schema_version"] = True
            invalid_cases.append(("schema_version", payload))
            payload = dict(valid)
            payload["passed"] = False
            invalid_cases.append(("passed", payload))
            payload = dict(valid)
            payload["checks"] = dict(valid["checks"])
            payload["checks"].pop(next(iter(payload["checks"])))
            invalid_cases.append(("checks", payload))
            payload = dict(valid)
            payload["checks"] = dict(valid["checks"])
            payload["checks"][next(iter(payload["checks"]))] = 1
            invalid_cases.append(("booleans", payload))
            payload = dict(valid)
            payload["manifest_run_id"] = "another-run"
            invalid_cases.append(("manifest_run_id", payload))
            payload = dict(valid)
            payload["evidence_sha256"] = dict(valid["evidence_sha256"])
            payload["evidence_sha256"]["truth_bag"] = "c" * 64
            invalid_cases.append(("truth_bag SHA256", payload))

            for expected_error, payload in invalid_cases:
                with self.subTest(expected_error=expected_error):
                    RUNNER._atomic_json(report_path, payload)
                    with self.assertRaisesRegex(
                        RUNNER.CampaignError, expected_error
                    ):
                        RUNNER._validate_offline_evaluator_result(
                            returncode=0,
                            report_path=report_path,
                            expected_run_id="run-1",
                            expected_evidence_sha256=expected_hashes,
                        )

            RUNNER._atomic_json(report_path, valid)
            with self.assertRaisesRegex(RUNNER.CampaignError, "exited 2"):
                RUNNER._validate_offline_evaluator_result(
                    returncode=2,
                    report_path=report_path,
                    expected_run_id="run-1",
                    expected_evidence_sha256=expected_hashes,
                )

    def test_zero_exit_without_offline_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RUNNER.CampaignError, "report.json"):
                RUNNER._validate_offline_evaluator_result(
                    returncode=0,
                    report_path=Path(temporary) / "report.json",
                    expected_run_id="run-1",
                    expected_evidence_sha256={
                        "team_bag": "a" * 64,
                        "truth_bag": "b" * 64,
                    },
                )

    def test_safety_return_precedes_all_evidence_shutdown(self):
        class FakeProcess:
            def __init__(self, name, events):
                self.name = name
                self.events = events

            def stop(self):
                self.events.append("stop:" + self.name)

        with tempfile.TemporaryDirectory() as temporary:
            events = []
            team_bag = FakeProcess("team_bag", events)
            truth_bag = FakeProcess("truth_bag", events)
            truth = FakeProcess("offline_truth_sampler", events)

            def return_home(name, *, timeout):
                events.append("return:{}:{:.0f}".format(name, timeout))
                return RUNNER.TriggerResponse(True, "return accepted")

            with mock.patch.object(RUNNER, "_call_trigger", side_effect=return_home):
                payload = RUNNER._safety_first_evidence_shutdown(
                    Path(temporary),
                    return_required=True,
                    reason="KeyboardInterrupt",
                    recorders=(team_bag, truth_bag),
                    truth=truth,
                )
            self.assertEqual(
                [
                    "return:/team/fleet/return_home:10",
                    "stop:team_bag",
                    "stop:truth_bag",
                    "stop:offline_truth_sampler",
                ],
                events,
            )
            self.assertTrue(payload["return_home"]["accepted"])

    def test_every_start_attempt_requires_an_idempotent_safety_return(self):
        self.assertTrue(
            RUNNER._safety_return_required(
                fleet_start_attempted=True,
                fleet_start_explicitly_rejected=False,
                monitor=None,
            )
        )
        self.assertTrue(
            RUNNER._safety_return_required(
                fleet_start_attempted=True,
                fleet_start_explicitly_rejected=True,
                monitor=None,
            )
        )

        class PossiblyAirborneMonitor:
            @staticmethod
            def evidence():
                return (
                    RUNNER.VehicleEvidence(0, True, False, 1, 0.1, 0.1),
                    RUNNER.VehicleEvidence(1, True, True, 2, 0.1, 0.1),
                    RUNNER.VehicleEvidence(2, True, False, 1, 0.1, 0.1),
                )

        self.assertTrue(
            RUNNER._safety_return_required(
                fleet_start_attempted=False,
                fleet_start_explicitly_rejected=False,
                monitor=PossiblyAirborneMonitor(),
            )
        )

    def test_immutable_manifest_has_pending_status_not_a_final_verdict(self):
        source = {"status": "FINALIZING", "passed": True, "run_id": "run-1"}
        manifest = RUNNER._closed_evidence_manifest(source)
        self.assertEqual("EVIDENCE_CLOSED_PENDING_EVALUATION", manifest["status"])
        self.assertFalse(manifest["passed"])
        self.assertEqual("campaign_report.json", manifest["verdict_source"])
        self.assertEqual("FINALIZING", source["status"])


if __name__ == "__main__":
    unittest.main()
