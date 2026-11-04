#!/usr/bin/env python3
import unittest

from zhihang_target_fusion.observation_gate import ObservationGate


class ObservationGateTest(unittest.TestCase):
    def gate(self):
        return ObservationGate(
            world_bounds_xy=(-25, 2025, -1025, 1025),
            maximum_speed_by_class_mps={"suv_camo": 1.5, "person_red": 1.5},
            jump_slack_m=12.0,
            reset_after_sec=30.0,
        )

    def test_rejects_outside_search_rectangle(self):
        result = self.gate().evaluate(1, 6, "suv_camo", (2025.1, 0.0))
        self.assertFalse(result.accepted)
        self.assertIn("bounds", result.reason)

    def test_rejects_repeated_impossible_dynamic_jump_without_moving_anchor(self):
        gate = self.gate()
        self.assertTrue(gate.evaluate(1, 6, "suv_camo", (100.0, 100.0)).accepted)
        for stamp in (1_000_000_001, 2_000_000_001):
            result = gate.evaluate(stamp, 6, "suv_camo", (500.0, 500.0))
            self.assertFalse(result.accepted)
            self.assertIn("speed", result.reason)
        self.assertTrue(gate.evaluate(
            2_000_000_002, 6, "suv_camo", (102.0, 100.0)).accepted)

    def test_static_observations_do_not_receive_motion_gate(self):
        gate = self.gate()
        self.assertTrue(gate.evaluate(1, 0, "prius_hybrid", (10.0, 10.0)).accepted)
        self.assertTrue(gate.evaluate(2, 0, "prius_hybrid", (1000.0, 500.0)).accepted)


if __name__ == "__main__":
    unittest.main()
