from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProductionBoundaryTest(unittest.TestCase):
    def test_default_launch_cannot_publish_official_topics(self):
        launch = (ROOT / "launch/score_shadow.launch").read_text(encoding="utf-8")
        node = (ROOT / "scripts/score_adapter_node.py").read_text(encoding="utf-8")
        self.assertIn('name="enable_official_publish" default="false"', launch)
        self.assertIn("PUBLISH_OFFICIAL_SCORE_ONCE", node)
        self.assertIn("os.O_EXCL", node)
        self.assertIn("output/score_latches", node)
        self.assertNotIn("gazebo/model_states", node)

    def test_team_message_copy_is_byte_for_byte_equal_to_official_source(self):
        official = Path("/home/exusiai/zhihang_ws/src/custom_msgs/msg")
        team = ROOT.parent / "custom_msgs/msg"
        for filename in ("Category.msg", "CategoryInfo.msg"):
            self.assertEqual(
                (official / filename).read_bytes().rstrip(b"\n"),
                (team / filename).read_bytes().rstrip(b"\n"),
            )


if __name__ == "__main__":
    unittest.main()
