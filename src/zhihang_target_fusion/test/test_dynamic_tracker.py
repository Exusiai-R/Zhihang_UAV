#!/usr/bin/env python3
import unittest

from zhihang_target_fusion.dynamic_tracker import DynamicMeasurement, DynamicTargetTracker


SECOND = 1_000_000_000


def measurement(
        stamp_ns, class_id, class_name, xy, variance=0.01, confidence=0.8,
        source_id=""):
    return DynamicMeasurement.create(
        stamp_ns,
        class_id,
        class_name,
        xy,
        (variance, 0.0, 0.0, variance),
        confidence,
        source_id,
    )


class DynamicTargetTrackerTest(unittest.TestCase):
    def test_dynamic_semantic_boundary_and_class_name_contract(self):
        with self.assertRaisesRegex(ValueError, "only class IDs 6 and 7"):
            measurement(1, 5, "fire_truck", (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "disagree"):
            measurement(1, 7, "suv_camo", (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "only class IDs 6 and 7"):
            DynamicMeasurement(
                1, 5, "fire_truck", (0.0, 0.0), (1.0, 0.0, 0.0, 1.0))

    def test_three_hits_confirm_and_short_misses_are_retained(self):
        tracker = DynamicTargetTracker(confirm_hits=3, max_misses=3)
        for index in range(3):
            stamp = index * SECOND
            tracker.step(stamp, [
                measurement(stamp, 7, "person_red", (float(index), 0.0))])
        confirmed = tracker.export_snapshot()
        self.assertEqual(len(confirmed), 1)
        track_id = confirmed[0].track_id

        for index in range(3, 6):
            snapshots = tracker.step(index * SECOND, [])
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0].track_id, track_id)
            self.assertEqual(snapshots[0].misses, index - 2)

        self.assertEqual(tracker.step(6 * SECOND, []), ())

    def test_high_rate_empty_batches_do_not_accelerate_track_expiry(self):
        tracker = DynamicTargetTracker(confirm_hits=3, max_misses=3, max_coast_sec=3.0)
        tracker.step(SECOND, [
            measurement(SECOND, 7, "person_red", (0.0, 0.0), source_id="uav0")])
        for index in range(1, 21):
            stamp = SECOND + index * 50_000_000
            snapshots = tracker.step(stamp, [])
            self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0].misses, 1)
        self.assertEqual(tracker.step(4 * SECOND + 1, []), ())

    def test_simultaneous_cross_source_hits_share_one_track(self):
        tracker = DynamicTargetTracker(confirm_hits=3)
        for epoch in (1, 2, 3):
            stamp = epoch * SECOND
            snapshots = tracker.step(stamp, [
                measurement(
                    stamp, 7, "person_red", (2.0, 3.0), source_id="uav0"),
                measurement(
                    stamp, 7, "person_red", (2.1, 3.0), source_id="uav1"),
                measurement(
                    stamp, 7, "person_red", (1.9, 3.0), source_id="uav2"),
            ])
            self.assertEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0].hits, epoch)
        self.assertTrue(snapshots[0].confirmed)

    def test_crossing_same_class_tracks_keep_velocity_identity(self):
        tracker = DynamicTargetTracker(
            process_acceleration_std=0.1,
            initial_velocity_std=10.0,
            mahalanobis_gate_sq=25.0,
            confirm_hits=3,
        )
        initial = tracker.step(0, [
            measurement(0, 7, "person_red", (-3.0, 0.0)),
            measurement(0, 7, "person_red", (3.0, 0.0)),
        ])
        left_id, right_id = initial[0].track_id, initial[1].track_id
        tracker.step(SECOND, [
            measurement(SECOND, 7, "person_red", (-1.0, 0.0)),
            measurement(SECOND, 7, "person_red", (1.0, 0.0)),
        ])
        final = tracker.step(2 * SECOND, [
            measurement(2 * SECOND, 7, "person_red", (1.0, 0.0)),
            measurement(2 * SECOND, 7, "person_red", (-1.0, 0.0)),
        ])
        by_id = {track.track_id: track for track in final}

        self.assertEqual(by_id[left_id].first_position_xy, (-3.0, 0.0))
        self.assertEqual(by_id[left_id].last_observed_position_xy, (1.0, 0.0))
        self.assertGreater(by_id[left_id].velocity_xy[0], 0.0)
        self.assertEqual(by_id[right_id].first_position_xy, (3.0, 0.0))
        self.assertEqual(by_id[right_id].last_observed_position_xy, (-1.0, 0.0))
        self.assertLess(by_id[right_id].velocity_xy[0], 0.0)

    def test_different_dynamic_classes_never_associate(self):
        tracker = DynamicTargetTracker()
        tracker.step(0, [
            measurement(0, 6, "suv_camo", (0.0, 0.0)),
            measurement(0, 7, "person_red", (0.1, 0.0)),
        ])
        snapshots = tracker.step(SECOND, [
            measurement(SECOND, 6, "suv_camo", (0.2, 0.0)),
            measurement(SECOND, 7, "person_red", (-0.1, 0.0)),
        ])

        self.assertEqual(len(snapshots), 2)
        self.assertEqual(
            {track.class_id: track.hits for track in snapshots}, {6: 2, 7: 2})

    def test_time_rollback_and_equal_timestamp_are_rejected_without_mutation(self):
        tracker = DynamicTargetTracker()
        tracker.step(SECOND, [
            measurement(SECOND, 7, "person_red", (0.0, 0.0))])
        before = tracker.export_snapshot(confirmed_only=False)

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            tracker.step(SECOND, [])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            tracker.step(SECOND - 1, [])

        self.assertEqual(tracker.export_snapshot(confirmed_only=False), before)

    def test_mismatched_batch_timestamp_is_rejected_before_prediction(self):
        tracker = DynamicTargetTracker()
        tracker.step(SECOND, [
            measurement(SECOND, 7, "person_red", (0.0, 0.0))])
        before = tracker.export_snapshot(confirmed_only=False)
        with self.assertRaisesRegex(ValueError, "match the step timestamp"):
            tracker.step(2 * SECOND, [
                measurement(3 * SECOND, 7, "person_red", (1.0, 0.0))])
        self.assertEqual(tracker.export_snapshot(confirmed_only=False), before)

    def test_tracker_enforces_confirmation_and_miss_retention_contract(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            DynamicTargetTracker(confirm_hits=2)
        with self.assertRaisesRegex(ValueError, "either two or three"):
            DynamicTargetTracker(max_misses=1)


if __name__ == "__main__":
    unittest.main()
