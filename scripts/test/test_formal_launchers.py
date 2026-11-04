#!/usr/bin/env python3
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


class FormalLauncherTest(unittest.TestCase):
    def test_team_launcher_has_three_backends_and_no_truth_collection(self):
        text = (ROOT / "scripts/start_team_competition.sh").read_text()
        for value in ("remote", "local-cuda", "local-cpu"):
            self.assertIn(value, text)
        self.assertIn("enable_score_completion_fallback:=false", text)
        self.assertIn("enable_official_score_publish:=true", text)
        self.assertNotIn("_start_truth_sampler", text)
        self.assertNotIn("truth.bag", text)
        self.assertNotIn("run_three_uav_p2_campaign.py", text)

    def test_upper_host_server_requires_cuda(self):
        text = (ROOT / "tools/upper_host_inference/server.py").read_text()
        self.assertIn('execution_provider="cuda"', text)
        self.assertIn('"CUDAExecutionProvider"', (
            ROOT / "src/zhihang_perception_runtime/src/zhihang_perception_runtime/onnx_detector.py"
        ).read_text())


if __name__ == "__main__":
    unittest.main()
