import unittest

from zhihang_single_uav.qualification import QualificationLimits, evaluate_qualification


def _timing(count=100, p95=70.0, maximum=90.0):
    return {"count": count, "p50_ms": 66.0, "p95_ms": p95, "max_ms": maximum}


def _valid_run():
    states = (
        "PRESTREAM",
        "SET_OFFBOARD",
        "ARMING",
        "ARM_ACK_HOLD",
        "TAKEOFF",
        "MISSION",
        "RETURNING",
        "LANDING",
        "DISARMING",
        "COMPLETE",
    )
    events = []
    for sequence, state in enumerate(states):
        events.append(
            {
                "schema_version": 2,
                "run_id": "run-1",
                "sequence": sequence,
                "event_type": "transition",
                "sim_time": 100.0 + sequence,
                "state": state,
                "disposition": None,
            }
        )
    summary = {
        "schema_version": 2,
        "run_id": "run-1",
        "event_type": "terminal_summary",
        "state": "COMPLETE",
        "armed": False,
        "landed": True,
        "extra": {
            "waypoint_index": 5,
            "waypoint_count": 5,
            "interval_statistics": {
                "valid": True,
                "method": "streaming_fixed_histogram_upper_bound_v1",
                "bin_width_ms": 0.1,
                "max_tracked_ms": 2000.0,
                "max_samples_per_series": None,
                "rejected_samples": 0,
                "overflowed_series": [],
                "full": {"loop": _timing(), "setpoint": _timing()},
                "armed": {"loop": _timing(), "setpoint": _timing()},
            },
        },
        "recorder": {
            "dropped_events": 0,
            "write_errors": 0,
            "last_error": "",
        },
    }
    return summary, events


class QualificationTest(unittest.TestCase):
    def test_nominal_complete_run_passes(self):
        summary, events = _valid_run()
        result = evaluate_qualification(summary, events)
        self.assertTrue(result.passed)
        self.assertEqual(result.failures, ())

    def test_terminal_safety_and_recorder_fail_closed(self):
        summary, events = _valid_run()
        summary["armed"] = True
        summary["landed"] = None
        summary["recorder"]["dropped_events"] = 1
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("armed" in item for item in result.failures))
        self.assertTrue(any("landed" in item for item in result.failures))
        self.assertTrue(any("dropped_events" in item for item in result.failures))

    def test_failsafe_reject_and_incomplete_route_fail(self):
        summary, events = _valid_run()
        events.insert(
            -1,
            {
                "schema_version": 2,
                "run_id": "run-1",
                "sequence": 100,
                "event_type": "transition",
                "sim_time": 200.0,
                "state": "EMERGENCY_LAND",
                "disposition": "reject",
            },
        )
        summary["extra"]["waypoint_index"] = 4
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("forbidden" in item for item in result.failures))
        self.assertTrue(any("rejected" in item for item in result.failures))
        self.assertTrue(any("waypoint" in item for item in result.failures))

    def test_timing_limits_and_missing_evidence_fail(self):
        summary, events = _valid_run()
        summary["extra"]["interval_statistics"]["armed"]["loop"] = _timing(
            count=2, p95=200.0, maximum=600.0
        )
        summary["extra"]["interval_statistics"]["armed"].pop("setpoint")
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("control loop" in item for item in result.failures))
        self.assertTrue(any("setpoint timing" in item for item in result.failures))

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            QualificationLimits(loop_p95_ms=200.0, loop_max_ms=100.0)
        with self.assertRaises(ValueError):
            QualificationLimits(minimum_setpoint_samples=0)

    def test_unknown_or_coarse_streaming_timing_contract_fails(self):
        summary, events = _valid_run()
        timing = summary["extra"]["interval_statistics"]
        timing["method"] = "untrusted_approximation"
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("method" in item for item in result.failures))

        summary, events = _valid_run()
        summary["extra"]["interval_statistics"]["bin_width_ms"] = 1.0
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("too coarse" in item for item in result.failures))

    def test_v1_is_historical_and_rejected_by_default(self):
        summary, events = _valid_run()
        summary["schema_version"] = 1
        summary["extra"]["loop_intervals"] = _timing()
        summary["extra"]["setpoint_intervals"] = _timing()
        for event in events:
            event["schema_version"] = 1
        result = evaluate_qualification(summary, events)
        self.assertFalse(result.passed)
        self.assertTrue(any("historical" in failure for failure in result.failures))


if __name__ == "__main__":
    unittest.main()
