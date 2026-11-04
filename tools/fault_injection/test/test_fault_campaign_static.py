from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run_p1_fault_campaign.py"
sys.path.insert(0, str(ROOT))

from fault_campaign_core import KILL_TARGETS  # noqa: E402
from run_p1_fault_campaign import EvidenceLog, TeamStack  # noqa: E402


class FaultCampaignStaticTest(unittest.TestCase):
    def test_runtime_contains_no_truth_or_official_process_control(self):
        text = SCRIPT.read_text(encoding="utf-8")
        for forbidden in (
            "/gazebo/model_states",
            "/gazebo/set_model_states",
            "/zhihang2026/static_targets/pose",
            "/zhihang2026/dynamic_targets/pose",
            "deploy_zhihang.sh\", \"stop",
            "/home/exusiai/PX4_Firmware",
            "/home/exusiai/XTDrone",
        ):
            self.assertNotIn(forbidden, text)

    def test_kill_allowlist_is_exact(self):
        self.assertEqual(
            set(KILL_TARGETS.values()),
            {"/perception_runtime_uav0", "/zhihang_single_uav"},
        )

    def test_missing_authorization_refuses_before_ros_import(self):
        result = subprocess.run(
            (
                sys.executable,
                str(SCRIPT),
                "--case",
                "ground-perception-missing",
            ),
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=5.0,
            check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("authorization refused", result.stdout)

    def test_describe_is_read_only_and_needs_no_ros_master(self):
        result = subprocess.run(
            (
                sys.executable,
                str(SCRIPT),
                "--case",
                "all",
                "--describe",
            ),
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            timeout=5.0,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn('"air-mission-exit"', result.stdout)
        self.assertIn('"publish_messages": false', result.stdout)

    def test_team_stack_cleanup_cannot_signal_when_airborne(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence = EvidenceLog(root / "report.json", {"events": []})
            stack = TeamStack(root, root / "case", evidence)
            stack.process = Mock(pid=12345)
            airborne = __import__("fault_campaign_core").VehicleSnapshot(
                connected=True,
                armed=True,
                landed_state=2,
                state_age_sec=0.1,
                extended_state_age_sec=0.1,
                pose_age_sec=0.1,
            )
            with patch("run_p1_fault_campaign.os.killpg") as kill_group:
                with self.assertRaises(RuntimeError):
                    stack.stop_grounded(airborne)
                kill_group.assert_not_called()


if __name__ == "__main__":
    unittest.main()
