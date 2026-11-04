#!/usr/bin/env python3
import unittest

from zhihang_target_fusion.static_fusion import StaticMeasurement, StaticTargetFusion


def measurement(
        stamp_ns, class_id, class_name, xy, variance=1.0, confidence=0.8,
        source_id=""):
    return StaticMeasurement.create(
        stamp_ns,
        class_id,
        class_name,
        xy,
        (variance, 0.0, 0.0, variance),
        confidence,
        source_id,
    )


class StaticTargetFusionTest(unittest.TestCase):
    def test_simultaneous_cross_source_hits_merge_but_same_source_objects_do_not(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        for stamp in (1, 2, 3):
            snapshots = fusion.step(stamp, [
                measurement(
                    stamp, 0, "prius_hybrid", (10.0, 10.0), source_id="uav0"),
                measurement(
                    stamp, 0, "prius_hybrid", (10.1, 10.0), source_id="uav1"),
                measurement(
                    stamp, 0, "prius_hybrid", (9.9, 10.0), source_id="uav2"),
            ])
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0].hits, stamp)
        self.assertTrue(snapshots[0].confirmed)

        separate = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        snapshots = separate.step(1, [
            measurement(1, 0, "prius_hybrid", (0.0, 0.0), source_id="uav0"),
            measurement(1, 0, "prius_hybrid", (2.2, 0.0), source_id="uav0"),
        ])
        self.assertEqual(len(snapshots), 2)

    def test_static_semantic_boundary_and_class_name_contract(self):
        with self.assertRaisesRegex(ValueError, "only class IDs 0 through 5"):
            measurement(1, 6, "suv_camo", (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "disagree"):
            measurement(1, 0, "car_lexus", (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "only class IDs 0 through 5"):
            StaticMeasurement(
                1, 6, "suv_camo", (0.0, 0.0), (1.0, 0.0, 0.0, 1.0))

    def test_same_class_nearby_measurements_are_fused_and_confirmed(self):
        fusion = StaticTargetFusion(distance_gate_m=2.0, confirm_hits=3)
        first = fusion.add(measurement(
            1, 0, "prius_hybrid", (0.0, 0.0), variance=4.0))
        second = fusion.add(measurement(
            2, 0, "prius_hybrid", (1.0, 0.0), variance=1.0))
        third = fusion.add(measurement(
            3, 0, "prius_hybrid", (1.0, 0.0), variance=1.0))

        self.assertEqual(first.track_id, second.track_id)
        self.assertEqual(second.track_id, third.track_id)
        self.assertEqual(len(fusion), 1)
        self.assertFalse(second.confirmed)
        self.assertTrue(third.confirmed)
        self.assertAlmostEqual(third.position_xy[0], 8.0 / 9.0)
        self.assertAlmostEqual(third.covariance_xy[0], 4.0 / 9.0)
        self.assertEqual(len(fusion.export_snapshot()), 1)

    def test_gate_and_class_keep_distinct_static_targets_separate(self):
        fusion = StaticTargetFusion(distance_gate_m=1.0)
        fusion.add(measurement(1, 0, "prius_hybrid", (0.0, 0.0)))
        fusion.add(measurement(2, 0, "prius_hybrid", (5.0, 0.0)))
        fusion.add(measurement(3, 1, "car_lexus", (0.1, 0.0)))

        targets = fusion.export_snapshot(confirmed_only=False)
        self.assertEqual(len(targets), 3)
        self.assertEqual([target.class_id for target in targets], [0, 0, 1])

    def test_confirmation_threshold_cannot_be_lowered_below_three(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            StaticTargetFusion(confirm_hits=2)

    def test_invalid_covariance_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive definite"):
            StaticMeasurement.create(
                1, 0, "prius_hybrid", (0.0, 0.0), (1.0, 2.0, 2.0, 1.0))

    def test_batch_keeps_two_nearby_same_class_objects_one_to_one(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5)
        for stamp in (1, 2, 3):
            snapshots = fusion.step(stamp, [
                measurement(stamp, 0, "prius_hybrid", (0.0, 0.0)),
                measurement(stamp, 0, "prius_hybrid", (2.2, 0.0)),
            ])
        self.assertEqual(len(snapshots), 2)
        self.assertTrue(all(target.confirmed for target in snapshots))
        self.assertEqual([target.hits for target in snapshots], [3, 3])

    def test_confirmed_vehicle_duplicate_is_merged_conservatively(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        # A temporary projection jump places one physical vehicle outside the
        # normal association gate on alternating frames.  Since the two tracks
        # were never seen together, their overlapping physical footprints can
        # be consolidated after both become confirmed.
        for stamp, position in enumerate(
                ((0.0, 0.0), (2.8, 0.0)) * 3, start=1):
            snapshots = fusion.step(stamp, [measurement(
                stamp, 4, "prius_hybrid_camo", position)])
        self.assertEqual(1, len(snapshots))
        self.assertTrue(snapshots[0].confirmed)
        self.assertGreater(snapshots[0].covariance_xy[0], 0.1)

    def test_same_frame_close_vehicles_are_never_merged(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        for stamp in (1, 2, 3):
            snapshots = fusion.step(stamp, [
                measurement(
                    stamp, 5, "fire_truck", (0.0, 0.0), source_id="uav1"),
                measurement(
                    stamp, 5, "fire_truck", (3.0, 0.0), source_id="uav1"),
            ])
        self.assertEqual(2, len(snapshots))
        self.assertTrue(all(target.confirmed for target in snapshots))

    def test_adjacent_frame_vehicle_track_handoff_is_merged(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        for stamp in (1_000_000_000, 1_100_000_000, 1_200_000_000):
            snapshots = fusion.step(stamp, [measurement(
                stamp, 5, "fire_truck", (0.0, 0.0), source_id="uav2")])
        for stamp in (1_400_000_000, 1_500_000_000, 1_600_000_000):
            snapshots = fusion.step(stamp, [measurement(
                stamp, 5, "fire_truck", (2.8, 0.0), source_id="uav2")])
        self.assertEqual(1, len(snapshots))
        self.assertTrue(snapshots[0].confirmed)

    def test_close_confirmed_people_remain_separate(self):
        fusion = StaticTargetFusion(distance_gate_m=2.5, confirm_hits=3)
        for stamp in (1, 2, 3):
            snapshots = fusion.step(stamp, [
                measurement(stamp, 3, "person_white", (0.0, 0.0)),
                measurement(stamp, 3, "person_white", (0.8, 0.0)),
            ])
        self.assertEqual(2, len(snapshots))

    def test_same_or_older_frame_cannot_inflate_confirmation(self):
        fusion = StaticTargetFusion()
        fusion.add(measurement(10, 0, "prius_hybrid", (0.0, 0.0)))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            fusion.add(measurement(10, 0, "prius_hybrid", (0.1, 0.0)))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            fusion.step(9, [])
        target = fusion.export_snapshot(confirmed_only=False)[0]
        self.assertEqual(target.hits, 1)
        self.assertFalse(target.confirmed)


if __name__ == "__main__":
    unittest.main()
