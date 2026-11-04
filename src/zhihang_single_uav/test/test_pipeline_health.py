#!/usr/bin/env python3

import json
from pathlib import Path
import unittest

import yaml

from zhihang_single_uav.pipeline_health import (
    PipelineHealthAggregator,
    parse_mission_state,
)


class PipelineHealthAggregatorTest(unittest.TestCase):
    @staticmethod
    def make_aggregator():
        return PipelineHealthAggregator(
            freshness_timeout_sec=2.0,
            preflight_stable_sec=1.0,
            flight_grace_sec=0.75,
            mission_timeout_sec=1.0,
        )

    @staticmethod
    def observe_all(aggregator, now, ready=True):
        for name in ("runtime", "localizer", "fusion"):
            aggregator.observe_dependency(name, ready, now)

    def test_plain_and_json_mission_state_contract(self):
        self.assertEqual(parse_mission_state(" mission "), "MISSION")
        self.assertEqual(parse_mission_state(" following "), "FOLLOWING")
        self.assertEqual(parse_mission_state('{"state":"TAKEOFF"}'), "TAKEOFF")
        self.assertEqual(parse_mission_state("prearm_hold"), "PREARM_HOLD")
        self.assertEqual(parse_mission_state("arm_ack_hold"), "ARM_ACK_HOLD")
        self.assertEqual(parse_mission_state("holding"), "HOLDING")
        self.assertEqual(
            parse_mission_state("wait_land_clearance"), "WAIT_LAND_CLEARANCE"
        )
        self.assertEqual(
            parse_mission_state('{"mission_state":"returning"}'), "RETURNING"
        )
        for payload in (
            "",
            "FLYING",
            "{bad",
            "{}",
            '{"state":"MISSION","mission_state":"MISSION"}',
            "[]",
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_mission_state(payload)

    def test_preflight_requires_fresh_stable_dependencies_and_mission_source(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        missing_mission = aggregator.snapshot(1.0)
        self.assertFalse(missing_mission.healthy)
        self.assertEqual(missing_mission.state, "LOST")
        self.assertEqual(missing_mission.mission_source_reason, "missing")

        aggregator.observe_mission("WAIT_READY", 1.0)
        ready = aggregator.snapshot(1.0)
        self.assertTrue(ready.healthy)
        self.assertEqual(ready.state, "READY")

        stale_mission = aggregator.snapshot(2.01)
        self.assertFalse(stale_mission.healthy)
        self.assertEqual(stale_mission.mission_source_reason, "stale")

    def test_prearm_hold_is_valid_liveness_but_never_in_flight(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("PREARM_HOLD", 1.0)
        report = aggregator.snapshot(1.0)
        self.assertTrue(report.healthy)
        self.assertFalse(report.in_flight)
        self.assertEqual(report.mission_state, "PREARM_HOLD")

    def test_arm_ack_hold_is_a_potentially_armed_in_flight_state(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("ARM_ACK_HOLD", 1.0)
        report = aggregator.snapshot(1.0)
        self.assertTrue(report.healthy)
        self.assertTrue(report.in_flight)
        self.assertEqual(report.mission_state, "ARM_ACK_HOLD")

    def test_following_is_a_valid_healthy_in_flight_state(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 1.0)
        aggregator.observe_mission("FOLLOWING", 1.0)
        report = aggregator.snapshot(1.2)
        self.assertTrue(report.healthy)
        self.assertTrue(report.in_flight)
        self.assertEqual(report.mission_state, "FOLLOWING")

    def test_recovered_dependency_restarts_preflight_stability_window(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("PRESTREAM", 1.0)
        self.assertTrue(aggregator.snapshot(1.0).healthy)

        # This reproduces the short false/true pulse observed between two
        # aggregate publications in the GUI qualification bag.  The current
        # dependency fields are all ready, but the aggregate must re-earn its
        # continuous stability interval before it can permit arming.
        aggregator.observe_dependency("fusion", False, 1.1)
        aggregator.observe_dependency("fusion", True, 1.2)
        aggregator.observe_mission("PREARM_HOLD", 1.2)
        recovering = aggregator.snapshot(1.2)
        self.assertFalse(recovering.healthy)
        self.assertEqual(
            recovering.dependency_reasons,
            {"runtime": "ready", "localizer": "ready", "fusion": "ready"},
        )
        self.assertIn("stable long enough", recovering.gate.reason)

        self.observe_all(aggregator, 2.0)
        aggregator.observe_mission("PREARM_HOLD", 2.2)
        self.assertTrue(aggregator.snapshot(2.2).healthy)

    def test_airborne_transient_is_degraded_then_lost(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("MISSION", 1.0)
        self.assertTrue(aggregator.snapshot(1.0).healthy)

        aggregator.observe_dependency("runtime", False, 1.1)
        aggregator.observe_mission("MISSION", 1.7)
        degraded = aggregator.snapshot(1.7)
        self.assertTrue(degraded.healthy)
        self.assertEqual(degraded.state, "DEGRADED")
        self.assertEqual(degraded.dependency_reasons["runtime"], "not_ready")

        aggregator.observe_mission("MISSION", 1.85)
        lost = aggregator.snapshot(1.85)
        self.assertFalse(lost.healthy)
        self.assertEqual(lost.state, "LOST")

    def test_competition_config_recovers_observed_remote_gpu_pause(self):
        config_path = (
            Path(__file__).resolve().parents[1]
            / "config"
            / "pipeline_health_uav0.yaml"
        )
        with config_path.open("r", encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        self.assertEqual(float(config["flight_grace_sec"]), 300.0)
        aggregator = PipelineHealthAggregator(
            freshness_timeout_sec=float(config["freshness_timeout_sec"]),
            preflight_stable_sec=float(config["preflight_stable_sec"]),
            flight_grace_sec=float(config["flight_grace_sec"]),
            mission_timeout_sec=float(config["mission_timeout_sec"]),
        )
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("MISSION", 1.0)
        self.assertTrue(aggregator.snapshot(1.0).healthy)

        # The formal 20260811T143706Z bag contains a self-recovering 5.9 s
        # remote-GPU output gap.  It must degrade observability without
        # needlessly abandoning an otherwise healthy coverage flight.
        aggregator.observe_dependency("runtime", False, 1.1)
        aggregator.observe_mission("MISSION", 7.0)
        degraded = aggregator.snapshot(7.0)
        self.assertTrue(degraded.healthy)
        self.assertEqual(degraded.state, "DEGRADED")

        self.observe_all(aggregator, 7.0)
        recovered = aggregator.snapshot(7.0)
        self.assertTrue(recovered.healthy)
        self.assertEqual(recovered.state, "READY")

    def test_fleet_hold_and_landing_clearance_states_are_in_flight(self):
        for state in ("HOLDING", "WAIT_LAND_CLEARANCE"):
            with self.subTest(state=state):
                aggregator = self.make_aggregator()
                self.observe_all(aggregator, 0.0)
                aggregator.observe_mission(state, 1.0)
                report = aggregator.snapshot(1.0)
                self.assertTrue(report.healthy)
                self.assertTrue(report.in_flight)
                self.assertEqual(report.mission_state, state)

    def test_invalid_or_stale_mission_source_fails_closed_without_grace(self):
        aggregator = self.make_aggregator()
        self.observe_all(aggregator, 0.0)
        aggregator.observe_mission("MISSION", 0.5)
        self.assertTrue(aggregator.snapshot(1.0).healthy)

        aggregator.observe_mission("{bad", 1.1)
        invalid = aggregator.snapshot(1.1)
        self.assertFalse(invalid.healthy)
        self.assertEqual(invalid.state, "LOST")
        self.assertIn("invalid", invalid.mission_source_reason)

    def test_reason_json_always_names_every_dependency(self):
        aggregator = self.make_aggregator()
        aggregator.observe_dependency("runtime", True, 0.0)
        aggregator.observe_dependency("localizer", False, 0.0)
        aggregator.observe_mission("WAIT_READY", 0.0)
        report = aggregator.snapshot(0.1)
        reason = json.loads(report.reason_json)
        self.assertEqual(
            reason["dependencies"],
            {"fusion": "missing", "localizer": "not_ready", "runtime": "ready"},
        )

    def test_status_metrics_are_optional_validated_and_expire(self):
        aggregator = self.make_aggregator()
        aggregator.observe_status("runtime", '{"output_age_sec":0.2}', 0.0)
        aggregator.observe_status("localizer", '{"last_pose_match_gap_ms":4.5}', 0.0)
        aggregator.observe_status("fusion", '{"last_batch_age_sec":0.3}', 0.0)
        report = aggregator.snapshot(0.5)
        self.assertAlmostEqual(report.detector_output_age_sec, 0.2)
        self.assertAlmostEqual(report.pose_gap_ms, 4.5)
        self.assertAlmostEqual(report.localization_batch_age_sec, 0.3)

        aggregator.observe_status("runtime", '{"output_age_sec":"bad"}', 0.6)
        aggregator.observe_status("localizer", "not-json", 0.6)
        # Bad supplemental status neither changes the valid prior metric nor
        # the readiness gate; the metric expires on its original timestamp.
        self.assertAlmostEqual(aggregator.snapshot(1.0).detector_output_age_sec, 0.2)
        self.assertEqual(aggregator.snapshot(2.01).detector_output_age_sec, -1.0)


if __name__ == "__main__":
    unittest.main()
