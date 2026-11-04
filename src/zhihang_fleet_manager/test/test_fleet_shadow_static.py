from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


class FleetShadowStaticTest(unittest.TestCase):
    def test_launch_and_node_remain_non_controlling(self):
        package = Path(__file__).resolve().parents[1]
        node = (package / "scripts/fleet_shadow_node.py").read_text(encoding="utf-8")
        launch = (package / "launch/three_uav_coordination_shadow.launch").read_text(
            encoding="utf-8"
        )
        ET.fromstring(launch)
        for forbidden in (
            "/cmd_pose_enu",
            "/cmd_vel_flu",
            "/cmd",
            "/gazebo/model_states",
            "custom_msgs",
            "/score",
        ):
            self.assertNotIn(forbidden, node)
        self.assertIn("control_publishers_created\": False", node)
        self.assertIn("score_publishers_created\": False", node)

    def test_checked_in_config_cannot_plan_without_verified_boundary(self):
        package = Path(__file__).resolve().parents[1]
        config = (package / "config/fleet_shadow.yaml").read_text(encoding="utf-8")
        self.assertIn("planning_enabled: false", config)
        self.assertIn("state_timeout_sec: 6.0", config)
        self.assertNotIn("x_min:", config)
        self.assertNotIn("verification_ref:", config)


if __name__ == "__main__":
    unittest.main()
