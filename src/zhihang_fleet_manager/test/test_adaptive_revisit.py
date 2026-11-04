import unittest

from zhihang_fleet_manager.adaptive_revisit import (
    RevisitConfig,
    RevisitVehicle,
    SurveyCell,
    plan_active_revisits,
    revisit_priority,
)


class AdaptiveRevisitTest(unittest.TestCase):
    @staticmethod
    def config(**updates):
        values = dict(
            mission_deadline_sec=2100.0,
            landing_reserve_sec=300.0,
            required_passes=1,
            minimum_priority=0.30,
            maximum_tasks_per_uav=2,
        )
        values.update(updates)
        return RevisitConfig(**values)

    def test_missed_hidden_and_uncertain_cells_rank_above_settled_cells(self):
        config = self.config()
        missed = SurveyCell("missed", 10, 10, 0, None)
        settled = SurveyCell("settled", 20, 20, 2, 990, 0.95, 0.0, 0.2)
        hidden = SurveyCell("hidden", 30, 30, 1, 990, 0.6, 0.9, 20, True)
        missed_score, _ = revisit_priority(missed, 1000, config)
        settled_score, _ = revisit_priority(settled, 1000, config)
        hidden_score, reason = revisit_priority(hidden, 1000, config)
        self.assertGreater(missed_score, settled_score)
        self.assertGreater(hidden_score, settled_score)
        self.assertIn("hidden", reason)
        self.assertIn("confirmation", reason)

    def test_assigns_by_predicted_finish_and_never_spends_landing_reserve(self):
        vehicles = (
            RevisitVehicle(0, 0, 0, 10, 1000),
            RevisitVehicle(1, 1000, 0, 10, 100),
            RevisitVehicle(2, 0, 1000, 10, 100, healthy=False),
        )
        cells = (
            SurveyCell("east", 1050, 0, 0, None),
            SurveyCell("west", 50, 0, 0, None),
            SurveyCell("north", 1000, 100, 1, 500, 0.55, 0.8, 20, True),
        )
        plan = plan_active_revisits(cells, vehicles, 1000, self.config())
        self.assertTrue(plan.tasks)
        owner = {item.cell_id: item.uav_index for item in plan.tasks}
        self.assertEqual(1, owner["east"])
        self.assertEqual(0, owner["west"])
        self.assertNotIn(2, owner.values())
        self.assertTrue(all(item.predicted_finish_sec <= 1800 for item in plan.tasks))
        self.assertLessEqual(len(plan.tasks), 4)

    def test_no_time_or_no_healthy_aircraft_fails_closed(self):
        cell = SurveyCell("missed", 100, 0, 0, None)
        late = RevisitVehicle(0, 0, 0, 5, 1000)
        plan = plan_active_revisits((cell,), (late,), 1700, self.config())
        self.assertEqual((), plan.tasks)
        self.assertEqual(("missed",), plan.rejected_cell_ids)

    def test_results_are_deterministic_and_inputs_are_validated(self):
        vehicles = tuple(RevisitVehicle(i, i * 100, 0, 10, 0) for i in range(3))
        cells = tuple(SurveyCell("c{}".format(i), i * 50, 20, 0, None) for i in range(4))
        first = plan_active_revisits(cells, vehicles, 100, self.config())
        second = plan_active_revisits(tuple(reversed(cells)), vehicles, 100, self.config())
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            plan_active_revisits((cells[0], cells[0]), vehicles, 100, self.config())
        with self.assertRaises(ValueError):
            revisit_priority(SurveyCell("future", 0, 0, 1, 101), 100, self.config())


if __name__ == "__main__":
    unittest.main()
