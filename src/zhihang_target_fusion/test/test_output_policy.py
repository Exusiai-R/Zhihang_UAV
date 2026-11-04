#!/usr/bin/env python3
from dataclasses import replace
import unittest

from zhihang_target_fusion.dynamic_tracker import DynamicTrackSnapshot
from zhihang_target_fusion.output_policy import (
    select_dynamic_outputs,
    select_static_outputs,
    select_static_outputs_with_diagnostics,
)
from zhihang_target_fusion.static_fusion import StaticTargetSnapshot


SECOND = 1_000_000_000


def static(track_id, class_id, xy, hits, confirmed=True):
    return StaticTargetSnapshot(
        track_id, class_id,
        ("prius_hybrid", "car_lexus")[class_id], xy,
        (1.0, 0.0, 0.0, 1.0), 0.9, hits, confirmed, 1, 2,
    )


def dynamic(track_id, class_id, hits, misses=0, confirmed=True):
    name = "suv_camo" if class_id == 6 else "person_red"
    return DynamicTrackSnapshot(
        track_id, class_id, name, (1.0, 2.0), (0.1, 0.2),
        tuple(float(i == j) for i in range(4) for j in range(4)),
        0.9, hits, misses, confirmed, 1, (0.0, 0.0), 2, (1.0, 2.0), 2,
    )


class OutputPolicyTest(unittest.TestCase):
    def test_static_uses_strongest_cluster_then_anchor_representative(self):
        result = select_static_outputs((
            static(1, 0, (100.0, 0.0), 30),
            static(2, 0, (104.0, 0.0), 40),
            static(3, 0, (500.0, 0.0), 50),
            static(4, 1, (20.0, 0.0), 10),
            static(5, 1, (21.0, 0.0), 2, confirmed=False),
        ), cluster_radius_m=10.0, anchor_xy=(0.0, 0.0))
        self.assertEqual([row.track_id for row in result], [1, 2])

    def test_static_identity_does_not_change_when_stronger_candidate_changes(self):
        first = select_static_outputs((
            static(31, 1, (20.0, 0.0), 4),
        ))
        later = select_static_outputs((
            static(31, 1, (20.0, 0.0), 4),
            static(99, 1, (200.0, 0.0), 20),
        ))
        self.assertEqual([row.track_id for row in first], [2])
        self.assertEqual([row.track_id for row in later], [2])

    def test_static_quality_does_not_let_two_extra_single_source_hits_win(self):
        multi_view = replace(
            static(1, 0, (100.0, 0.0), 63),
            covariance_xy=(0.25, 0.0, 0.0, 0.25),
            source_count=3,
            mean_confidence=0.78,
        )
        repeated_distractor = replace(
            static(2, 0, (500.0, 0.0), 65),
            covariance_xy=(1.5, 0.0, 0.0, 1.5),
            source_count=1,
            mean_confidence=0.55,
        )
        selected, diagnostics = select_static_outputs_with_diagnostics(
            (multi_view, repeated_distractor), anchor_xy=(0.0, 0.0))
        self.assertAlmostEqual(100.0, selected[0].position_xy[0])
        self.assertEqual(1, diagnostics[0].selected_internal_track_id)
        self.assertFalse(diagnostics[0].needs_revisit)

    def test_high_confidence_true_candidate_beats_two_source_distractor(self):
        distractor = replace(
            static(2, 0, (638.57, 144.34), 87),
            covariance_xy=(0.01549, 0.0, 0.0, 0.01135),
            source_count=2,
            mean_confidence=0.77357,
        )
        genuine = replace(
            static(8, 0, (853.94, 21.95), 91),
            covariance_xy=(0.00886, 0.0, 0.0, 0.00886),
            source_count=1,
            mean_confidence=0.91155,
        )
        selected, diagnostics = select_static_outputs_with_diagnostics(
            (distractor, genuine), anchor_xy=(2.3, 8.0))
        self.assertAlmostEqual(853.94, selected[0].position_xy[0])
        self.assertEqual(8, diagnostics[0].selected_internal_track_id)

    def test_static_close_candidates_are_marked_for_revisit(self):
        first = replace(
            static(1, 0, (100.0, 0.0), 30),
            source_count=2, mean_confidence=0.70)
        second = replace(
            static(2, 0, (500.0, 0.0), 29),
            source_count=2, mean_confidence=0.69)
        _selected, diagnostics = select_static_outputs_with_diagnostics(
            (first, second), revisit_margin=0.08)
        self.assertTrue(diagnostics[0].needs_revisit)
        self.assertEqual(2, diagnostics[0].component_count)

    def test_dynamic_selects_one_and_keeps_identity_across_reacquisition(self):
        first = select_dynamic_outputs((dynamic(20, 7, 8), dynamic(21, 7, 4)))
        later = select_dynamic_outputs((dynamic(99, 7, 10),))
        self.assertEqual([row.track_id for row in first], [8])
        self.assertEqual([row.track_id for row in later], [8])

    def test_dynamic_motion_gate_rejects_static_false_positive(self):
        still = dynamic(20, 7, 8)
        moving = DynamicTrackSnapshot(
            21, 7, "person_red", (12.0, 2.0), (1.0, 0.0),
            still.covariance, 0.9, 8, 0, True, 1, (1.0, 2.0),
            2, (12.0, 2.0), 2,
        )
        self.assertEqual(select_dynamic_outputs(
            (still,), min_displacement_m=8.0), ())
        self.assertEqual([row.track_id for row in select_dynamic_outputs(
            (still, moving), min_displacement_m=8.0)], [8])

    def test_dynamic_motion_gate_can_be_tuned_per_class(self):
        person = replace(
            dynamic(20, 7, 8),
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(4.0, 0.0),
        )
        suv = replace(
            dynamic(21, 6, 8),
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(4.0, 0.0),
        )
        result = select_dynamic_outputs(
            (person, suv),
            min_displacement_m=5.0,
            min_displacement_by_class_m={"person_red": 3.0},
        )
        self.assertEqual([row.class_name for row in result], ["person_red"])

    def test_dynamic_motion_gate_is_validated(self):
        with self.assertRaises(ValueError):
            select_dynamic_outputs((), min_displacement_m=-1.0)
        with self.assertRaises(ValueError):
            select_dynamic_outputs((), max_instantaneous_speed_mps=0.0)
        with self.assertRaises(ValueError):
            select_dynamic_outputs(
                (), min_displacement_by_class_m={"person_red": -1.0})

    def test_dynamic_rejects_per_class_max_average_and_instantaneous_speed(self):
        suv = replace(
            dynamic(21, 6, 20),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=6 * SECOND,
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(10.0, 0.0),
            velocity_xy=(2.5, 0.0),
        )
        person = replace(
            dynamic(20, 7, 20),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=6 * SECOND,
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(10.0, 0.0),
            velocity_xy=(2.5, 0.0),
        )
        # Both pass the global 3.0 ceilings; only suv_camo is tightened.
        result = select_dynamic_outputs(
            (suv, person),
            min_displacement_m=5.0,
            max_average_speed_mps=3.0,
            max_average_speed_by_class_mps={"suv_camo": 2.0},
            max_instantaneous_speed_mps=3.0,
            max_instantaneous_speed_by_class_mps={"suv_camo": 2.0},
        )
        self.assertEqual([row.class_name for row in result], ["person_red"])

    def test_dynamic_per_class_speed_maps_are_validated(self):
        with self.assertRaises(ValueError):
            select_dynamic_outputs(
                (), max_average_speed_by_class_mps={"suv_camo": 0.0})
        with self.assertRaises(ValueError):
            select_dynamic_outputs(
                (), max_instantaneous_speed_by_class_mps={"suv_camo": -1.0})
        with self.assertRaises(TypeError):
            select_dynamic_outputs(
                (), max_average_speed_by_class_mps="suv_camo")

    def test_dynamic_rejects_implausible_instantaneous_speed(self):
        plausible = replace(
            dynamic(20, 7, 20),
            velocity_xy=(1.2, 0.2),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=11 * SECOND,
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(10.0, 0.0),
        )
        jumping = replace(plausible, track_id=21, hits=30, velocity_xy=(9.0, 0.0))
        result = select_dynamic_outputs(
            (plausible, jumping),
            min_displacement_m=5.0,
            max_average_speed_mps=2.5,
            max_instantaneous_speed_mps=3.0,
        )
        self.assertEqual(1, len(result))
        self.assertAlmostEqual(1.2, result[0].velocity_xy[0])

    def test_dynamic_rejects_impossible_speed_and_static_identity_conflict(self):
        static_row = static(2, 1, (100.0, 100.0), 10)
        too_fast = replace(
            dynamic(10, 7, 20),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=2 * SECOND,
            first_position_xy=(0.0, 0.0),
            last_observed_position_xy=(10.0, 0.0),
        )
        parked_on_static = replace(
            dynamic(11, 7, 30),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=4 * SECOND,
            first_position_xy=(101.0, 100.0),
            last_observed_position_xy=(104.0, 100.0),
        )
        crossing_static = replace(
            dynamic(12, 7, 15),
            first_stamp_ns=SECOND,
            last_observation_stamp_ns=9 * SECOND,
            first_position_xy=(101.0, 100.0),
            last_observed_position_xy=(121.0, 100.0),
        )
        result = select_dynamic_outputs(
            (too_fast, parked_on_static, crossing_static),
            min_displacement_m=2.0,
            max_average_speed_mps=3.0,
            static_snapshots=(static_row,),
            static_clearance_m=15.0,
        )
        self.assertEqual(1, len(result))
        self.assertEqual(8, result[0].track_id)
        self.assertEqual(
            crossing_static.first_position_xy, result[0].first_position_xy)
        self.assertEqual(
            crossing_static.last_observed_position_xy,
            result[0].last_observed_position_xy,
        )

    def test_tentative_tracks_are_not_published(self):
        self.assertEqual((), select_static_outputs((
            static(1, 0, (0.0, 0.0), 2, confirmed=False),)))
        self.assertEqual((), select_dynamic_outputs((
            dynamic(1, 6, 2, confirmed=False),)))


if __name__ == "__main__":
    unittest.main()
