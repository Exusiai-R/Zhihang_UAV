"""Unit tests for the sustained-motion dynamic observation gate."""

import unittest

from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement
from zhihang_target_fusion.spatiotemporal_gate import SpatiotemporalMotionGate


def measurement(stamp_ns, x, y, class_id=6, name="suv_camo", uav="uav0"):
    return DynamicMeasurement.create(
        stamp_ns, class_id, name, (x, y), (1.0, 0.0, 0.0, 1.0), 0.7, uav
    )


class SpatiotemporalMotionGateTest(unittest.TestCase):
    def test_truly_static_jitter_is_never_admitted(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_speed_mps=0.3,
            max_speed_mps=2.5,
        )
        admitted = 0
        stamp = 1_000_000_000
        for index in range(30):
            # A stationary misdetection with bounded jitter stays below the
            # 0.3 m/s floor and is never admitted to the tracker.
            x = 375.0 + (index % 4) * 0.3
            y = 375.0 + (index % 3) * 0.2
            stamp += 200_000_000
            admitted += len(gate.filter(stamp, [measurement(stamp, x, y)]))
        self.assertEqual(admitted, 0)
        self.assertGreater(gate.rejected_measurements, 0)
        self.assertEqual(gate.activated_clusters, 0)

    def test_sustained_motion_is_admitted_after_verification(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_speed_mps=0.3,
            max_speed_mps=1.5,
        )
        admitted = []
        stamp = 1_000_000_000
        x, y = 800.0, 300.0
        for index in range(25):
            x += 0.2
            y += 0.04
            stamp += 200_000_000
            admitted.extend(gate.filter(stamp, [measurement(stamp, x, y)]))
        self.assertGreater(len(admitted), 0)
        self.assertEqual(gate.activated_clusters, 1)
        # Verification window (~3 s) is dropped; sustained motion after it is kept.
        self.assertGreaterEqual(len(admitted), 5)

    def test_person_can_use_a_shorter_class_specific_verification_window(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_duration_by_class_sec={"person_red": 1.0},
            min_speed_mps=0.3,
            max_speed_mps=1.5,
        )
        stamp = 1_000_000_000
        admitted = []
        for index in range(12):
            stamp += 200_000_000
            admitted.extend(gate.filter(
                stamp, [measurement(
                    stamp, 800.0 + 0.2 * index, 300.0,
                    class_id=7, name="person_red")]))
        self.assertEqual(gate.activated_clusters, 1)
        self.assertGreaterEqual(len(admitted), 7)

    def test_activated_cluster_does_not_admit_a_far_jump(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_speed_mps=0.3,
            max_speed_mps=1.5,
        )
        stamp = 1_000_000_000
        # Activate a cluster with genuine 1 m/s motion.
        for index in range(20):
            stamp += 200_000_000
            gate.filter(
                stamp, [measurement(stamp, 800.0 + 0.2 * index, 300.0)])
        self.assertEqual(gate.activated_clusters, 1)
        # A distant observation from the same UAV/class must start a new
        # cluster and stay rejected, not ride through the activated cluster.
        admitted = gate.filter(
            stamp + 200_000_000, [measurement(stamp + 200_000_000, 1500.0, 300.0)])
        self.assertEqual(admitted, ())
        self.assertEqual(gate.counters()["live_clusters"], 2)
        self.assertEqual(gate.activated_clusters, 1)

    def test_sources_never_share_a_spatiotemporal_cluster(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_speed_mps=0.3,
            max_speed_mps=1.5,
        )
        stamp = 1_000_000_000
        for index in range(20):
            stamp += 200_000_000
            gate.filter(
                stamp, [measurement(stamp, 800.0 + 0.2 * index, 300.0, uav="uav0")])
            # A second UAV observing a different location must not reset or
            # share uav0's cluster.
            gate.filter(
                stamp, [measurement(stamp, 200.0, 300.0, uav="uav1")])
        self.assertEqual(gate.activated_clusters, 1)
        self.assertGreaterEqual(gate.counters()["live_clusters"], 2)

    def test_motion_gate_rejects_and_recovers_after_timeout(self):
        gate = SpatiotemporalMotionGate(
            cluster_radius_m=15.0,
            min_duration_sec=3.0,
            min_speed_mps=0.3,
            max_speed_mps=1.5,
            cluster_timeout_sec=5.0,
        )
        stamp = 1_000_000_000
        for _ in range(10):
            stamp += 200_000_000
            gate.filter(stamp, [measurement(stamp, 500.0, 500.0)])
        # Idle far beyond the timeout; the stale cluster is dropped.
        stamp += 6_000_000_000
        gate.filter(stamp, [measurement(stamp, 500.0, 500.0)])
        self.assertEqual(gate.counters()["live_clusters"], 1)


if __name__ == "__main__":
    unittest.main()
