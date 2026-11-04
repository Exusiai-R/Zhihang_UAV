import unittest

from zhihang_offline_eval.metrics import (
    BoxDetection,
    PointTarget,
    TrackSample,
    class_hungarian_boxes,
    evaluate_dynamic_tracks,
    evaluate_static_tracks,
)


class OfflineMetricsTest(unittest.TestCase):
    def test_class_hungarian_does_not_cross_classes(self):
        predictions = (
            BoxDetection("car", (0, 0, 10, 10)),
            BoxDetection("person", (20, 20, 30, 30)),
        )
        truth = (
            BoxDetection("person", (0, 0, 10, 10)),
            BoxDetection("person", (20, 20, 30, 30)),
        )
        result = class_hungarian_boxes(predictions, truth)
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)

    def test_static_localization_and_duplicate_metrics(self):
        truth = (PointTarget("car", 0, 0, "a"), PointTarget("person", 10, 0, "b"))
        predicted = (
            PointTarget("car", 1, 0, "1"),
            PointTarget("person", 10, 2, "2"),
            PointTarget("car", 30, 30, "3"),
        )
        result = evaluate_static_tracks(predicted, truth, merge_gate_m=8)
        self.assertEqual(result["confirmed_count"], 2)
        self.assertEqual(result["duplicate_count"], 1)
        self.assertEqual(result["localization_median_m"], 1.5)

    def test_dynamic_switch_is_counted(self):
        truth = {
            1: (PointTarget("person_red", 0, 0, "red"),),
            2: (PointTarget("person_red", 1, 0, "red"),),
        }
        samples = (
            TrackSample(1, 10, "person_red", 0, 0),
            TrackSample(2, 11, "person_red", 1, 0),
        )
        result = evaluate_dynamic_tracks(samples, truth)
        self.assertEqual(result["id_switches"], 1)
        self.assertEqual(result["tracked_objects"], 1)

    def test_dynamic_nearest_stamp_has_deterministic_earlier_tie_break(self):
        truth = {
            100: (PointTarget("person_red", 0, 0, "red"),),
            200: (PointTarget("person_red", 100, 0, "red"),),
        }
        samples = (TrackSample(150, 7, "person_red", 0, 0),)
        result = evaluate_dynamic_tracks(
            samples, truth, alignment_tolerance_ns=60
        )
        self.assertEqual(result["associated_samples"], 1)
        self.assertEqual(result["confirmed_classes"], ("person_red",))


if __name__ == "__main__":
    unittest.main()
