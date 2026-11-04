#!/usr/bin/env python3

import importlib.util
import contextlib
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch


WORKSPACE = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "single_uav_qualification_runner",
    str(WORKSPACE / "scripts" / "run_single_uav_qualification.py"),
)
RUNNER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(RUNNER)


class QualificationRunnerGroundProofTest(unittest.TestCase):
    def test_ground_proof_uses_one_ros_subscriber_process(self):
        completed = subprocess.CompletedProcess(
            args=("rosrun",), returncode=0, stdout='{"passed": true}\n'
        )
        with patch.object(RUNNER, "_run", return_value=completed) as run:
            self.assertTrue(
                RUNNER._wait_continuous_ground(
                    WORKSPACE,
                    10.0,
                    require_terminal=True,
                    stable_sec=3.0,
                )
            )
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [
            "rosrun",
            "zhihang_single_uav",
            "continuous_ground_proof_node.py",
        ])
        self.assertIn("--require-terminal", command)
        for flag, expected in (
            ("--state-max-age-sec", "6.0"),
            ("--extended-max-age-sec", "4.0"),
            ("--status-max-age-sec", "2.5"),
            ("--max-span-sec", "6.0"),
            ("--minimum-samples", "2"),
        ):
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertEqual(run.call_count, 1)

    def test_prestart_proof_omits_terminal_flag_but_keeps_status_helper(self):
        completed = subprocess.CompletedProcess(
            args=("rosrun",), returncode=0, stdout='{"passed": true}\n'
        )
        with patch.object(RUNNER, "_run", return_value=completed) as run:
            self.assertTrue(
                RUNNER._wait_continuous_ground(
                    WORKSPACE,
                    8.0,
                    require_terminal=False,
                )
            )
        command = run.call_args.args[0]
        self.assertNotIn("--require-terminal", command)
        self.assertEqual(command.count("continuous_ground_proof_node.py"), 1)

    def test_ground_proof_failure_surfaces_json_diagnostic(self):
        completed = subprocess.CompletedProcess(
            args=("rosrun",),
            returncode=2,
            stdout='{"outcome":"TIMEOUT","passed":false}\n',
        )
        diagnostic = io.StringIO()
        with patch.object(RUNNER, "_run", return_value=completed), contextlib.redirect_stderr(
            diagnostic
        ):
            self.assertFalse(
                RUNNER._wait_continuous_ground(
                    WORKSPACE,
                    1.0,
                    require_terminal=True,
                )
            )
        self.assertIn('"outcome":"TIMEOUT"', diagnostic.getvalue())

    def test_ground_proof_outer_timeout_fails_closed(self):
        timeout = subprocess.TimeoutExpired(
            "rosrun", 11.0, output="partial diagnostic"
        )
        diagnostic = io.StringIO()
        with patch.object(RUNNER, "_run", side_effect=timeout), contextlib.redirect_stderr(
            diagnostic
        ):
            self.assertFalse(
                RUNNER._wait_continuous_ground(
                    WORKSPACE,
                    1.0,
                    require_terminal=True,
                )
            )
        self.assertIn("RUNNER_TIMEOUT", diagnostic.getvalue())

    def test_return_rpc_timeout_is_recorded_without_escaping_cleanup(self):
        timeout = subprocess.TimeoutExpired(
            "rosservice", 10.0, output="partial response"
        )
        with tempfile.TemporaryDirectory() as root, patch.object(
            RUNNER, "_run", side_effect=timeout
        ):
            log_path = Path(root) / "return.log"
            self.assertFalse(
                RUNNER._best_effort_return_home(WORKSPACE, log_path)
            )
            self.assertIn("exceeded its 10s", log_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
