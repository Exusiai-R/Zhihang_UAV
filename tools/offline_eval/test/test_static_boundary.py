from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[3]


class OfflineTruthBoundaryTest(unittest.TestCase):
    def test_model_states_subscription_is_confined_to_offline_sampler(self):
        sampler = (ROOT / "tools/offline_eval/truth_sampler_node.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('"/gazebo/model_states"', sampler)
        production = (
            ROOT / "src/zhihang_single_uav/launch/three_uav_system.launch"
        ).read_text(encoding="utf-8")
        self.assertNotIn("/gazebo/model_states", production)
        self.assertNotIn("offline_truth", production)


if __name__ == "__main__":
    unittest.main()
