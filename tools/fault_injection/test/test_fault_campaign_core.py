from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fault_campaign_core import (  # noqa: E402
    AIRBORNE_AUTHORIZATION,
    CAMPAIGN_AUTHORIZATION,
    FaultCase,
    UnsafeCleanupError,
    VehicleSnapshot,
    atomic_write_json,
    authorize,
    case_contract,
    cleanup_permitted,
    kill_target,
    require_cleanup_safe,
    select_cases,
    validate_output_directory,
)


def _snapshot(**overrides):
    values = {
        "connected": True,
        "armed": False,
        "landed_state": 1,
        "state_age_sec": 0.1,
        "extended_state_age_sec": 0.1,
        "pose_age_sec": 0.1,
        "x": 2.0,
        "y": 8.0,
        "z": 0.0,
    }
    values.update(overrides)
    return VehicleSnapshot(**values)


class FaultCampaignCoreTest(unittest.TestCase):
    def test_case_selection_is_fixed_and_ordered(self):
        selected = select_cases("all")
        self.assertEqual(
            [case.value for case in selected],
            [
                "ground-perception-missing",
                "ground-competing-setpoint",
                "air-perception-exit",
                "air-mission-exit",
            ],
        )
        with self.assertRaises(ValueError):
            select_cases("kill-any-node")

    def test_authorization_is_exact_and_airborne_has_a_second_gate(self):
        ground = (FaultCase.GROUND_PERCEPTION_MISSING,)
        authorize(ground, CAMPAIGN_AUTHORIZATION, "")
        for invalid in ("", CAMPAIGN_AUTHORIZATION + " ", "RUN_P1_FAULT_CAMPAIGN"):
            with self.assertRaises(ValueError):
                authorize(ground, invalid, "")

        airborne = (FaultCase.AIR_MISSION_EXIT,)
        with self.assertRaises(ValueError):
            authorize(airborne, CAMPAIGN_AUTHORIZATION, "")
        with self.assertRaises(ValueError):
            authorize(
                airborne,
                CAMPAIGN_AUTHORIZATION,
                AIRBORNE_AUTHORIZATION + " ",
            )
        authorize(airborne, CAMPAIGN_AUTHORIZATION, AIRBORNE_AUTHORIZATION)

    def test_node_termination_allowlist_has_only_team_nodes(self):
        self.assertEqual(
            kill_target(FaultCase.GROUND_PERCEPTION_MISSING),
            "/perception_runtime_uav0",
        )
        self.assertEqual(
            kill_target(FaultCase.AIR_PERCEPTION_EXIT),
            "/perception_runtime_uav0",
        )
        self.assertEqual(kill_target(FaultCase.AIR_MISSION_EXIT), "/zhihang_single_uav")
        with self.assertRaises(ValueError):
            kill_target(FaultCase.GROUND_COMPETING_SETPOINT)

    def test_cleanup_requires_fresh_grounded_and_disarmed_evidence(self):
        safe = _snapshot()
        self.assertTrue(safe.cleanup_safe())
        require_cleanup_safe(safe)
        for unsafe in (
            _snapshot(connected=False),
            _snapshot(armed=True),
            _snapshot(landed_state=2),
            _snapshot(state_age_sec=3.0),
            _snapshot(extended_state_age_sec=float("inf")),
            _snapshot(pose_age_sec=-0.1),
        ):
            self.assertFalse(unsafe.cleanup_safe())
            with self.assertRaises(UnsafeCleanupError):
                require_cleanup_safe(unsafe)

    def test_airborne_and_final_radius_checks_are_explicit(self):
        airborne = _snapshot(armed=True, landed_state=2, x=35.0, y=15.0, z=10.0)
        self.assertTrue(airborne.airborne())
        self.assertFalse(airborne.cleanup_safe())
        self.assertTrue(airborne.within_horizontal_radius((2.0, 8.0), 100.0))
        self.assertFalse(airborne.within_horizontal_radius((200.0, 200.0), 100.0))

    def test_successful_start_latches_cleanup_closed_until_recovery(self):
        apparently_grounded = _snapshot()
        self.assertTrue(
            cleanup_permitted(
                apparently_grounded,
                control_committed=False,
                recovery_verified=False,
            )
        )
        self.assertFalse(
            cleanup_permitted(
                apparently_grounded,
                control_committed=True,
                recovery_verified=False,
            )
        )
        self.assertTrue(
            cleanup_permitted(
                apparently_grounded,
                control_committed=True,
                recovery_verified=True,
            )
        )

    def test_contract_never_publishes_a_competing_pose(self):
        contract = case_contract(FaultCase.GROUND_COMPETING_SETPOINT)
        self.assertEqual(
            contract["registered_topic"],
            "/xtdrone/standard_vtol_0/cmd_pose_enu",
        )
        self.assertIs(contract["publish_messages"], False)

    def test_output_confinement_and_atomic_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "output"
            candidate = root / "fault_campaigns" / "run"
            self.assertEqual(validate_output_directory(candidate, root), candidate.resolve())
            with self.assertRaises(ValueError):
                validate_output_directory(Path(temporary) / "outside", root)
            path = candidate / "report.json"
            atomic_write_json(path, {"passed": False})
            atomic_write_json(path, {"passed": True})
            self.assertEqual(path.read_text(encoding="utf-8"), '{\n  "passed": true\n}\n')
            self.assertFalse(list(candidate.glob(".report.json.tmp.*")))


if __name__ == "__main__":
    unittest.main()
