import math
import unittest

from zhihang_score_adapter.score_core import (
    DynamicTrackHistory,
    FallbackObservation,
    TrackRecord,
    complete_score_records,
    freeze_score_results,
    select_dynamic_score_records,
)


SECOND = 1_000_000_000


def record(
        track_id, class_id, name, *, first=10, last=20, hits=3,
        confidence=0.8, position_xy=None, first_xy=None, last_xy=None):
    position_xy = (
        (100.25 + track_id, -20.5) if position_xy is None else position_xy)
    first_xy = (1.0 + track_id, 2.0) if first_xy is None else first_xy
    last_xy = (3.0 + track_id, 4.0) if last_xy is None else last_xy
    return TrackRecord(
        track_id=track_id,
        class_id=class_id,
        class_name=name,
        state=1,
        first_seen_ns=first,
        last_seen_ns=last,
        position_xy=position_xy,
        first_position_xy=first_xy,
        last_observed_position_xy=last_xy,
        hit_count=hits,
        confidence=confidence,
    )


class ScoreCoreTest(unittest.TestCase):
    def test_completion_fallback_prefers_weak_observation_then_placeholder(self):
        header = 10 * SECOND
        static = tuple(
            record(class_id + 1, class_id, "static_{}".format(class_id))
            for class_id in range(5)
        )
        dynamic = (record(7, 6, "suv_camo"),)
        observations = {
            5: (FallbackObservation(
                8 * SECOND, 5, (321.0, -123.0), 0.71),),
            7: (
                FallbackObservation(7 * SECOND, 7, (900.0, 10.0), 0.30),
                FallbackObservation(9 * SECOND, 7, (902.0, 10.0), 0.40),
            ),
        }
        completed_static, completed_dynamic, diagnostics = complete_score_records(
            header, static, dynamic, observations)
        self.assertEqual(set(range(6)), {row.class_id for row in completed_static})
        self.assertEqual({6, 7}, {row.class_id for row in completed_dynamic})
        fire = next(row for row in completed_static if row.class_id == 5)
        person = next(row for row in completed_dynamic if row.class_id == 7)
        self.assertEqual((321.0, -123.0), fire.position_xy)
        self.assertEqual((900.0, 10.0), person.first_position_xy)
        self.assertEqual((902.0, 10.0), person.last_observed_position_xy)
        self.assertTrue(any("person_red" in row for row in diagnostics))
        freeze_score_results(header, completed_static, completed_dynamic)

    def test_completion_fallback_is_deterministic_without_observations(self):
        header = 10 * SECOND
        first = complete_score_records(header, (), (), {})
        second = complete_score_records(header, (), (), {})
        self.assertEqual(first, second)
        self.assertEqual(6, len(first[0]))
        self.assertEqual(2, len(first[1]))
        static_rows, dynamic_rows = freeze_score_results(
            header, first[0], first[1])
        self.assertEqual(6, len(static_rows))
        self.assertEqual(4, len(dynamic_rows))

    def test_dynamic_history_survives_empty_updates_and_separates_reacquisition(self):
        history = DynamicTrackHistory()
        first = record(8, 6, "suv_camo", first=10, last=20)
        second = record(8, 6, "suv_camo", first=40, last=60, hits=8)
        history.update((first,))
        history.update(())
        self.assertEqual((first,), history.snapshot())

        history.update((second,))
        fragments = history.snapshot()
        self.assertEqual((first, second), fragments)

        extended_second = record(
            8, 6, "suv_camo", first=40, last=80, hits=10,
            last_xy=(9.0, 4.0))
        history.update((extended_second,))
        fragments = history.snapshot()
        self.assertEqual(2, len(fragments))
        self.assertEqual((40, 80), (
            fragments[1].first_seen_ns, fragments[1].last_seen_ns))
        self.assertEqual((9.0, 4.0), fragments[1].last_observed_position_xy)

        history.update((record(20, 7, "person_red", first=15, last=25),))
        self.assertEqual([6, 6, 7], [item.class_id for item in history.snapshot()])

    def test_dynamic_selection_rejects_static_overlap_and_impossible_speed(self):
        static = (record(
            1, 0, "prius_hybrid", first=1, last=2,
            position_xy=(100.0, 100.0),
            first_xy=(100.0, 100.0), last_xy=(100.0, 100.0)),)
        overlap = record(
            2, 6, "suv_camo", first=SECOND, last=2 * SECOND,
            hits=20, first_xy=(101.0, 100.0), last_xy=(102.0, 100.0))
        too_fast = record(
            3, 6, "suv_camo", first=SECOND, last=2 * SECOND,
            hits=30, first_xy=(0.0, 0.0), last_xy=(10.0, 0.0))
        plausible = record(
            4, 6, "suv_camo", first=SECOND, last=3 * SECOND,
            hits=8, first_xy=(0.0, 0.0), last_xy=(2.0, 0.0))
        weaker = record(
            5, 6, "suv_camo", first=SECOND, last=4 * SECOND,
            hits=4, first_xy=(0.0, 10.0), last_xy=(3.0, 10.0))
        selected = select_dynamic_score_records(
            static, (overlap, too_fast, weaker, plausible))
        self.assertEqual((plausible,), selected)

    def test_static_is_coarse_and_dynamic_is_start_then_end(self):
        static_input = tuple(
            record(class_id + 1, class_id, "static_{}".format(class_id))
            for class_id in range(6)
        )
        static_rows, dynamic_rows = freeze_score_results(
            100,
            static_input,
            (
                record(7, 6, "suv_camo", first=20, last=70),
                record(8, 7, "person_red", first=30, last=80),
            ),
        )
        self.assertEqual([row.model_name for row in static_rows], ["static_target"] * 6)
        self.assertEqual([row.timestamp for row in static_rows], [10] * 6)
        self.assertEqual(
            [(row.timestamp, row.model_name, row.x, row.y) for row in dynamic_rows],
            [
                (20, "suv_camo", 8.0, 2.0),
                (70, "suv_camo", 10.0, 4.0),
                (30, "person_red", 9.0, 2.0),
                (80, "person_red", 11.0, 4.0),
            ],
        )

    def test_capacity_empty_tentative_duplicate_and_future_fail_closed(self):
        valid_static = tuple(
            record(class_id + 1, class_id, "static_{}".format(class_id))
            for class_id in range(6)
        )
        valid_dynamic = (
            record(7, 6, "suv_camo"),
            record(8, 7, "person_red"),
        )
        invalid_cases = (
            ((), valid_dynamic, "static result is incomplete"),
            (valid_static, (), "empty dynamic"),
            (valid_static, (record(7, 6, "suv_camo"),), "incomplete"),
            (
                valid_static,
                tuple(record(i + 1, 6, "suv_camo") for i in range(10))
                + (record(20, 7, "person_red"),),
                "endpoint pairs",
            ),
            ((valid_static[0], valid_static[0]), valid_dynamic, "duplicate"),
        )
        for static_rows, dynamic_rows, pattern in invalid_cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                freeze_score_results(100, static_rows, dynamic_rows)

        with self.assertRaisesRegex(ValueError, "confirmed"):
            TrackRecord(
                1, 0, "prius_hybrid", 0, 10, 20,
                (0.0, 0.0), (0.0, 0.0), (0.0, 0.0),
            )
        with self.assertRaisesRegex(ValueError, "after publication"):
            freeze_score_results(5, valid_static, valid_dynamic)

    def test_fragment_selection_blocks_distant_false_person_near_static(self):
        static = (record(
            3, 2, "car_opel", first=1, last=2,
            position_xy=(1506.0, -635.0),
            first_xy=(1506.0, -635.0), last_xy=(1506.0, -635.0)),)
        true_person = record(
            8, 7, "person_red", first=100 * SECOND, last=106 * SECOND,
            hits=28, first_xy=(812.5, 447.8), last_xy=(814.3, 453.9))
        false_person = record(
            8, 7, "person_red", first=200 * SECOND, last=206 * SECOND,
            hits=40, first_xy=(1514.0, -640.0), last_xy=(1510.7, -635.0))
        selected = select_dynamic_score_records(
            static, (true_person, false_person))
        self.assertEqual((true_person,), selected)

    def test_nonfinite_and_reversed_track_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            TrackRecord(
                1, 0, "prius_hybrid", 1, 1, 2,
                (math.nan, 0.0), (0.0, 0.0), (0.0, 0.0),
            )
        with self.assertRaisesRegex(ValueError, "reversed"):
            record(1, 7, "person_red", first=20, last=10)


if __name__ == "__main__":
    unittest.main()
