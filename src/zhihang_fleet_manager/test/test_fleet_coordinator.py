import unittest

from zhihang_fleet_manager.fleet_coordinator import (
    FleetCoordinator,
    UavObservation,
)


def observation(index, now, **updates):
    values = {
        "connected": True,
        "healthy": True,
        "armed": False,
        "mission_state": "SHADOW_READY",
    }
    values.update(updates)
    return UavObservation(index, now, **values)


class FleetCoordinatorTest(unittest.TestCase):
    @staticmethod
    def coordinator(**updates):
        return FleetCoordinator(
            ("strip-0", "strip-1", "strip-2"),
            status_timeout_sec=updates.get("status_timeout_sec", 2.0),
            failure_grace_sec=updates.get("failure_grace_sec", 3.0),
            max_reassignments_per_task=updates.get("max_reassignments", 2),
        )

    @staticmethod
    def observe_all(coordinator, now):
        for index in range(3):
            coordinator.observe(observation(index, now))

    def test_initial_assignment_is_unique_and_stable(self):
        coordinator = self.coordinator()
        self.observe_all(coordinator, 0.0)
        snapshot = coordinator.snapshot(0.0)
        self.assertEqual([item.assigned_uav for item in snapshot.assignments], [0, 1, 2])
        self.assertEqual(snapshot.ready_vehicle_count, 3)
        self.assertTrue(all(item.generation == 0 for item in snapshot.assignments))

    def test_transient_failure_is_at_risk_then_reassigned_to_least_load(self):
        coordinator = self.coordinator()
        self.observe_all(coordinator, 0.0)
        coordinator.snapshot(0.0)
        coordinator.observe(observation(1, 1.0, healthy=False))
        at_risk = coordinator.snapshot(1.0).assignments[1]
        self.assertEqual(at_risk.state, "AT_RISK")
        self.assertEqual(at_risk.assigned_uav, 1)

        coordinator.observe(observation(0, 4.0))
        coordinator.observe(observation(2, 4.0))
        moved = coordinator.snapshot(4.0).assignments[1]
        self.assertEqual(moved.state, "REASSIGNED")
        self.assertEqual(moved.assigned_uav, 0)
        self.assertEqual(moved.generation, 1)

        coordinator.observe(observation(1, 5.0))
        recovered = coordinator.snapshot(5.0).assignments[1]
        self.assertEqual(recovered.assigned_uav, 0)

    def test_no_candidate_leaves_task_unassigned_until_recovery(self):
        coordinator = self.coordinator(failure_grace_sec=1.0)
        self.observe_all(coordinator, 0.0)
        coordinator.snapshot(0.0)
        for index in range(3):
            coordinator.observe(observation(index, 0.1, connected=False))
        snapshot = coordinator.snapshot(1.2)
        self.assertTrue(all(item.assigned_uav is None for item in snapshot.assignments))
        self.assertTrue(all(item.state == "UNASSIGNED" for item in snapshot.assignments))

        coordinator.observe(observation(2, 1.3))
        recovered = coordinator.snapshot(1.3)
        self.assertTrue(all(item.assigned_uav == 2 for item in recovered.assignments))

    def test_stale_status_is_unavailable_and_completion_requires_owner(self):
        coordinator = self.coordinator(status_timeout_sec=1.0)
        self.observe_all(coordinator, 0.0)
        stale = coordinator.snapshot(1.01)
        self.assertEqual(stale.ready_vehicle_count, 0)
        self.assertTrue(all(item.reason == "stale" for item in stale.vehicles))

        coordinator = self.coordinator()
        self.observe_all(coordinator, 0.0)
        coordinator.snapshot(0.0)
        with self.assertRaises(ValueError):
            coordinator.complete_task(1, "strip-0", 0.1)
        coordinator.complete_task(0, "strip-0", 0.1)
        snapshot = coordinator.snapshot(0.1)
        self.assertEqual(snapshot.assignments[0].state, "COMPLETED")
        self.assertEqual(snapshot.completed_task_count, 1)

    def test_validation_rejects_ambiguous_or_backwards_inputs(self):
        with self.assertRaises(ValueError):
            FleetCoordinator(("same", "same", "third"))
        with self.assertRaises(ValueError):
            UavObservation(3, 0.0, True, True, False, "READY")
        coordinator = self.coordinator()
        coordinator.observe(observation(0, 2.0))
        with self.assertRaises(ValueError):
            coordinator.observe(observation(0, 1.0))
        coordinator.snapshot(2.0)
        with self.assertRaises(ValueError):
            coordinator.snapshot(1.0)


if __name__ == "__main__":
    unittest.main()
