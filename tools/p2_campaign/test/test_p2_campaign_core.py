from pathlib import Path
import sys
import unittest


P2_TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2_TOOLS))

from p2_campaign_core import (
    FULL_CAMPAIGN_MODE,
    SMOKE_CAMPAIGN_MODE,
    FleetAirborneTracker,
    MissionCleanupEvidence,
    MissionDispatchEvidence,
    StableReadinessGate,
    VehicleEvidence,
    campaign_mode,
    fleet_cleanup_safe,
    fleet_adapter_cleanup_safe,
    forecast_evidence,
    full_qualification_passed,
    mission_dispatch_ready,
    ready_progress,
    smoke_operational_passed,
    validate_full_flight_artifacts,
)


class Row:
    def __init__(self, index):
        self.uav_index = index
        self.connected = True
        self.healthy = True
        self.armed = False
        self.landed = True
        self.transform_ready = True
        self.perception_ready = True
        self.failure_reason = ""


class Progress:
    authorized = True
    phase = "WAITING_READY"
    vehicles = [Row(0), Row(1), Row(2)]


class P2CampaignCoreTest(unittest.TestCase):
    @staticmethod
    def _flight_artifact(index, *, run_id=None):
        actual_run_id = run_id or "run-uav{}".format(index)
        commit = "a" * 40
        plan_hash = "b" * 64
        return {
            "path": "/evidence/{}".format(actual_run_id),
            "summary": {
                "schema_version": 2,
                "run_id": actual_run_id,
                "state": "COMPLETE",
                "armed": False,
                "landed": True,
            },
            "manifest": {
                "schema_version": 2,
                "run_id": actual_run_id,
                "uav_id": index,
                "sim_run_id": "simulation-1",
                "git": {"commit": commit, "dirty": False},
                "effective_parameters": {
                    "control_authorized": True,
                    "fleet_plan": {
                        "plan_id": "plan-1",
                        "plan_hash": plan_hash,
                        "generation": 0,
                    },
                },
            },
            "analyzer": {"passed": True, "run_id": actual_run_id},
        }

    def test_cleanup_requires_three_fresh_grounded_vehicles(self):
        rows = [VehicleEvidence(i, True, False, 1, 0.2, 0.3) for i in range(3)]
        self.assertTrue(fleet_cleanup_safe(rows))
        cadence_limit_rows = [
            VehicleEvidence(i, True, False, 1, 6.0, 4.0) for i in range(3)
        ]
        self.assertTrue(fleet_cleanup_safe(cadence_limit_rows))
        self.assertFalse(fleet_cleanup_safe(rows[:2]))
        self.assertFalse(fleet_cleanup_safe(rows[:2] + [VehicleEvidence(2, True, True, 2, 0.1, 0.1)]))
        self.assertFalse(fleet_cleanup_safe(rows[:2] + [VehicleEvidence(2, True, False, 1, 9.0, 0.1)]))
        self.assertFalse(
            fleet_cleanup_safe(
                rows[:2] + [VehicleEvidence(2, True, False, 1, 6.01, 0.1)]
            )
        )
        self.assertFalse(
            fleet_cleanup_safe(
                rows[:2] + [VehicleEvidence(2, True, False, 1, 0.1, 4.01)]
            )
        )

    def test_adapter_cleanup_requires_fresh_terminal_and_closed_arm_transactions(self):
        rows = [
            MissionCleanupEvidence(i, "COMPLETE", False, True, 0.2)
            for i in range(3)
        ]
        self.assertTrue(fleet_adapter_cleanup_safe(rows, "COMPLETE"))
        cadence_limit_rows = [
            MissionCleanupEvidence(i, "COMPLETE", False, True, 2.5)
            for i in range(3)
        ]
        self.assertTrue(fleet_adapter_cleanup_safe(cadence_limit_rows, "COMPLETE"))
        self.assertFalse(fleet_adapter_cleanup_safe(rows[:2], "COMPLETE"))
        for replacement in (
            MissionCleanupEvidence(2, "FAILSAFE_LATCHED", False, True, 0.1),
            MissionCleanupEvidence(2, "ABORTED", True, True, 0.1),
            MissionCleanupEvidence(2, "ABORTED", False, True, 2.51),
        ):
            with self.subTest(replacement=replacement):
                self.assertFalse(
                    fleet_adapter_cleanup_safe(rows[:2] + [replacement], "COMPLETE")
                )

        cancelled = [
            MissionCleanupEvidence(i, "WAIT_READY", False, False, 0.2)
            for i in range(3)
        ]
        self.assertTrue(
            fleet_adapter_cleanup_safe(cancelled, "FAILED_GROUNDED")
        )
        self.assertFalse(fleet_adapter_cleanup_safe(cancelled, "RETURNING"))

    def test_capacity_forecast_uses_measured_rtf_and_reserve(self):
        result = forecast_evidence(
            bytes_written=60_000_000,
            pilot_wall_sec=60,
            pilot_sim_sec=30,
            expected_remaining_sim_sec=3600,
            free_bytes=20_000_000_000,
            reserve_bytes=8_000_000_000,
        )
        self.assertAlmostEqual(result["real_time_factor"], 0.5)
        self.assertAlmostEqual(result["predicted_remaining_wall_sec"], 7200)
        self.assertTrue(result["accepted"])
        rejected = dict(result)
        rejected = forecast_evidence(
            bytes_written=600_000_000,
            pilot_wall_sec=60,
            pilot_sim_sec=30,
            expected_remaining_sim_sec=3600,
            free_bytes=9_000_000_000,
            reserve_bytes=8_000_000_000,
        )
        self.assertFalse(rejected["accepted"])

    def test_progress_is_fail_closed(self):
        self.assertTrue(ready_progress(Progress()))
        progress = Progress()
        progress.vehicles = [Row(0), Row(1)]
        self.assertFalse(ready_progress(progress))
        progress = Progress()
        progress.vehicles = [Row(0), Row(1), Row(2)]
        progress.vehicles[1].transform_ready = False
        self.assertFalse(ready_progress(progress))

    def test_mission_dispatch_requires_three_fresh_stable_wait_ready_adapters(self):
        rows = [
            MissionDispatchEvidence(i, "WAIT_READY", True, 4.0, False, 0.5)
            for i in range(3)
        ]
        self.assertTrue(mission_dispatch_ready(rows))
        self.assertFalse(mission_dispatch_ready(rows[:2]))
        self.assertFalse(mission_dispatch_ready(rows[:2] + [rows[1]]))

        invalid = (
            MissionDispatchEvidence(2, "PREARM_HOLD", True, 4.0, False, 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", False, 4.0, False, 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", "true", 4.0, False, 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", True, 3.999, False, 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", True, 4.0, True, 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", True, 4.0, "false", 0.5),
            MissionDispatchEvidence(2, "WAIT_READY", True, 4.0, False, 2.001),
            MissionDispatchEvidence(2, "WAIT_READY", True, float("nan"), False, 0.5),
            MissionDispatchEvidence(True, "WAIT_READY", True, 4.0, False, 0.5),
        )
        for replacement in invalid:
            with self.subTest(replacement=replacement):
                self.assertFalse(mission_dispatch_ready(rows[:2] + [replacement]))

        for kwargs in (
            {"min_preflight_stable_sec": 0.0},
            {"max_age_sec": float("inf")},
        ):
            with self.assertRaises(ValueError):
                mission_dispatch_ready(rows, **kwargs)

    def test_campaign_mode_keeps_smoke_permanently_separate(self):
        self.assertEqual(FULL_CAMPAIGN_MODE, campaign_mode(None))
        self.assertEqual(SMOKE_CAMPAIGN_MODE, campaign_mode(30.0))
        for invalid in (0.0, -1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                campaign_mode(invalid)

    def test_smoke_can_never_receive_full_qualification_pass(self):
        complete = dict(
            fleet_complete=True,
            grounded=True,
            error_free=True,
            vehicle_artifacts_accepted=True,
            offline_acceptance_passed=True,
        )
        self.assertTrue(full_qualification_passed(FULL_CAMPAIGN_MODE, **complete))
        self.assertFalse(full_qualification_passed(SMOKE_CAMPAIGN_MODE, **complete))
        incomplete = dict(complete)
        incomplete["grounded"] = False
        self.assertFalse(full_qualification_passed(FULL_CAMPAIGN_MODE, **incomplete))

    def test_smoke_verdict_requires_all_three_airborne_proofs_and_timer(self):
        complete = dict(
            fleet_complete=True,
            grounded=True,
            return_requested=True,
            return_accepted=True,
            all_uavs_airborne_proven=True,
            timer_started_after_airborne=True,
            error_free=True,
            team_bag_closed=True,
            truth_bag_closed=True,
        )
        self.assertTrue(smoke_operational_passed(SMOKE_CAMPAIGN_MODE, **complete))
        for field in ("all_uavs_airborne_proven", "timer_started_after_airborne"):
            incomplete = dict(complete)
            incomplete[field] = False
            self.assertFalse(
                smoke_operational_passed(SMOKE_CAMPAIGN_MODE, **incomplete)
            )
        self.assertFalse(smoke_operational_passed(FULL_CAMPAIGN_MODE, **complete))

    def test_continuous_readiness_gate_resets_on_one_bad_sample(self):
        gate = StableReadinessGate(2.0)
        self.assertFalse(gate.observe(True, 10.0))
        self.assertFalse(gate.observe(True, 11.9))
        self.assertFalse(gate.observe(False, 12.0))
        self.assertFalse(gate.observe(True, 13.0))
        self.assertTrue(gate.observe(True, 15.0))
        self.assertAlmostEqual(gate.observed_duration_sec, 2.0)
        with self.assertRaises(ValueError):
            gate.observe(True, 14.9)

    def test_smoke_airborne_tracker_requires_fresh_positive_proof_for_each_uav(self):
        tracker = FleetAirborneTracker()
        rows = [VehicleEvidence(i, True, True, 3, 0.2, 0.3) for i in range(3)]
        rows[1] = VehicleEvidence(1, True, False, 3, 0.2, 0.3)
        rows[2] = VehicleEvidence(2, True, True, 3, 4.0, 0.3)
        self.assertFalse(tracker.observe(rows))
        self.assertEqual((1, 2), tracker.missing_indices)

        # Proof is latched per vehicle, but undefined landed state never counts.
        self.assertFalse(
            tracker.observe((VehicleEvidence(1, True, True, 0, 0.1, 0.1),))
        )
        self.assertFalse(
            tracker.observe((VehicleEvidence(1, True, True, 2, 0.1, 0.1),))
        )
        self.assertTrue(
            tracker.observe((VehicleEvidence(2, True, True, 4, 0.1, 0.1),))
        )
        self.assertTrue(tracker.complete)
        self.assertEqual((), tracker.missing_indices)

    def test_full_artifacts_require_exactly_one_consistent_run_per_uav(self):
        rows = [self._flight_artifact(index) for index in range(3)]
        verdict = validate_full_flight_artifacts(
            rows,
            expected_git_commit="a" * 40,
            expected_sim_run_id="simulation-1",
            expected_plan_id="plan-1",
            expected_plan_hash="b" * 64,
        )
        self.assertTrue(verdict["accepted"], verdict["failures"])
        self.assertEqual([0, 1, 2], [row["uav_index"] for row in verdict["vehicles"]])

    def test_full_artifacts_fail_closed_on_duplicate_or_inconsistent_commit(self):
        rows = [self._flight_artifact(index) for index in range(3)]
        rows[2]["manifest"]["uav_id"] = 1
        rows[1]["manifest"]["effective_parameters"]["fleet_plan"]["plan_hash"] = "c" * 64
        rows[0]["summary"]["landed"] = False
        rows[0]["analyzer"]["passed"] = False
        verdict = validate_full_flight_artifacts(
            rows,
            expected_git_commit="a" * 40,
            expected_sim_run_id="simulation-1",
            expected_plan_id="plan-1",
            expected_plan_hash="b" * 64,
        )
        self.assertFalse(verdict["accepted"])
        failures = "\n".join(verdict["failures"])
        self.assertIn("uav0 lacks disarmed + landed", failures)
        self.assertIn("uav0 single-UAV analyzer did not pass", failures)
        self.assertIn("uav1 committed plan hash", failures)
        self.assertIn("uav0/uav1/uav2 exactly once", failures)

    def test_full_artifacts_reject_missing_pair(self):
        verdict = validate_full_flight_artifacts(
            [self._flight_artifact(0), self._flight_artifact(1)],
            expected_git_commit="a" * 40,
            expected_sim_run_id="simulation-1",
            expected_plan_id="plan-1",
            expected_plan_hash="b" * 64,
        )
        self.assertFalse(verdict["accepted"])
        self.assertIn("exactly three", "\n".join(verdict["failures"]))


if __name__ == "__main__":
    unittest.main()
