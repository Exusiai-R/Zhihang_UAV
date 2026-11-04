import unittest

from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement
from zhihang_target_fusion.provisional_candidates import ProvisionalCandidateArbiter


def measurement(stamp_ns, source_id, x, y, confidence=0.9):
    return DynamicMeasurement.create(
        stamp_ns, 7, "person_red", (x, y), (1.0, 0.0, 0.0, 1.0),
        confidence, source_id)


class _StaticSnapshot:
    def __init__(self, x, y, confirmed=True):
        self.position_xy = (x, y)
        self.confirmed = confirmed


class ProvisionalCandidateArbiterTest(unittest.TestCase):
    def setUp(self):
        self.arbiter = ProvisionalCandidateArbiter(
            ("uav0", "uav1", "uav2"), required_hits=2)

    def test_two_close_hits_assign_the_actual_observer(self):
        first = self.arbiter.update(
            1_000_000_000, (measurement(1_000_000_000, "uav1", 100, 50),))
        self.assertEqual(first["uav1"], ())
        second = self.arbiter.update(
            1_200_000_000, (measurement(1_200_000_000, "uav1", 100.2, 50.1),))
        self.assertEqual(len(second["uav1"]), 1)
        self.assertEqual(second["uav1"][0].source_id, "uav1")
        self.assertEqual(second["uav0"], ())

    def test_one_class_has_only_one_owner(self):
        self.arbiter.update(1_000_000_000, (
            measurement(1_000_000_000, "uav0", 100, 50),
            measurement(1_000_000_000, "uav1", 101, 50),
        ))
        output = self.arbiter.update(1_200_000_000, (
            measurement(1_200_000_000, "uav0", 100.2, 50),
            measurement(1_200_000_000, "uav1", 101.2, 50),
        ))
        self.assertEqual(sum(bool(value) for value in output.values()), 1)

    def test_candidate_near_confirmed_static_is_rejected(self):
        static = (_StaticSnapshot(100.0, 50.0),)
        self.arbiter.update(
            1_000_000_000,
            (measurement(1_000_000_000, "uav2", 102, 51),), static)
        output = self.arbiter.update(
            1_200_000_000,
            (measurement(1_200_000_000, "uav2", 102.2, 51),), static)
        self.assertEqual(output["uav2"], ())

    def test_large_time_gap_does_not_confirm(self):
        self.arbiter.update(
            1_000_000_000, (measurement(1_000_000_000, "uav0", 100, 50),))
        output = self.arbiter.update(
            2_000_000_000, (measurement(2_000_000_000, "uav0", 100.2, 50),))
        self.assertEqual(output["uav0"], ())


if __name__ == "__main__":
    unittest.main()
