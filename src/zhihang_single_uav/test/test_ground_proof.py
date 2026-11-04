#!/usr/bin/env python3

import json
import unittest

from zhihang_single_uav.ground_proof import ContinuousGroundProof


class ContinuousGroundProofTest(unittest.TestCase):
    @staticmethod
    def _status(state="COMPLETE", pending=False):
        return json.dumps(
            {
                "state": state,
                "arm_transaction_pending": pending,
            }
        )

    def _observe_safe(self, proof, received_at=0.0, status=None):
        for _ in range(2):
            proof.observe_state(
                connected=True, armed=False, received_at=received_at
            )
            proof.observe_extended_state(
                landed_state=1, received_at=received_at
            )
            proof.observe_status(
                data=self._status() if status is None else status,
                received_at=received_at,
            )

    def test_passes_only_after_continuous_wall_clock_window(self):
        proof = ContinuousGroundProof(
            require_terminal=True,
            state_max_age_sec=10.0,
            extended_max_age_sec=10.0,
            status_max_age_sec=10.0,
            max_span_sec=2.0,
            stable_sec=3.0,
        )
        self._observe_safe(proof, 10.0)
        self.assertFalse(proof.evaluate(12.999).passed)
        result = proof.evaluate(13.0)
        self.assertTrue(result.passed)
        self.assertTrue(result.safe_now)
        self.assertEqual(result.diagnostics["clock"], "monotonic_receive_time")

    def test_prestart_proof_uses_mavros_without_requiring_team_adapter(self):
        proof = ContinuousGroundProof(
            require_terminal=False,
            state_max_age_sec=2.0,
            extended_max_age_sec=2.0,
            max_span_sec=2.0,
            stable_sec=1.0,
        )
        proof.observe_state(connected=True, armed=False, received_at=0.0)
        proof.observe_extended_state(landed_state=1, received_at=0.0)
        proof.observe_state(connected=True, armed=False, received_at=0.0)
        proof.observe_extended_state(landed_state=1, received_at=0.0)
        # The helper still subscribes, but an absent/broken team adapter cannot
        # prevent safe cleanup before any mission-start attempt.
        proof.observe_status(data="not-json", received_at=0.5)
        result = proof.evaluate(1.0)
        self.assertTrue(result.passed)
        self.assertNotIn("status", result.diagnostics["samples"])
        self.assertTrue(proof.evaluate(2.0).safe_now)
        stale = proof.evaluate(2.000001)
        self.assertFalse(stale.safe_now)
        self.assertIn("stale_state", stale.diagnostics["reasons"])

    def test_terminal_proof_requires_fresh_team_status(self):
        proof = ContinuousGroundProof(
            require_terminal=True,
            state_max_age_sec=2.0,
            extended_max_age_sec=2.0,
            status_max_age_sec=2.0,
            max_span_sec=2.0,
            stable_sec=1.0,
        )
        proof.observe_state(connected=True, armed=False, received_at=1.0)
        proof.observe_extended_state(landed_state=1, received_at=1.0)
        missing = proof.evaluate(1.0)
        self.assertFalse(missing.safe_now)
        self.assertIn("missing_status", missing.diagnostics["reasons"])
        proof.observe_status(data=self._status(), received_at=0.0)
        stale = proof.evaluate(2.000001)
        self.assertFalse(stale.safe_now)
        self.assertIn("stale_status", stale.diagnostics["reasons"])

    def test_receive_time_span_is_bounded(self):
        proof = ContinuousGroundProof(
            require_terminal=True,
            state_max_age_sec=10.0,
            extended_max_age_sec=10.0,
            status_max_age_sec=10.0,
            max_span_sec=2.0,
            stable_sec=1.0,
        )
        proof.observe_state(connected=True, armed=False, received_at=1.0)
        proof.observe_extended_state(landed_state=1, received_at=2.0)
        proof.observe_status(data=self._status(), received_at=3.01)
        result = proof.evaluate(3.01)
        self.assertFalse(result.safe_now)
        self.assertIn("receive_span_exceeded", result.diagnostics["reasons"])

    def test_transient_armed_callback_resets_stability_immediately(self):
        proof = ContinuousGroundProof(
            require_terminal=True,
            state_max_age_sec=100.0,
            extended_max_age_sec=100.0,
            status_max_age_sec=100.0,
            max_span_sec=100.0,
            stable_sec=3.0,
        )
        self._observe_safe(proof, 0.0)
        self.assertFalse(proof.evaluate(2.0).passed)

        # Both callbacks arrive between two external evaluate calls.  The
        # unsafe callback must still break the continuous proof window.
        proof.observe_state(connected=True, armed=True, received_at=2.1)
        proof.observe_state(connected=True, armed=False, received_at=2.1)
        self.assertFalse(proof.evaluate(5.09).passed)
        self.assertTrue(proof.evaluate(5.100001).passed)

    def test_terminal_proof_requires_closed_arm_transaction(self):
        for status, expected_reason in (
            (self._status("MISSION", False), "mission_not_terminal"),
            (self._status("ABORTED", True), "arm_transaction_not_closed"),
            ("not-json", "invalid_team_status"),
        ):
            with self.subTest(status=status):
                proof = ContinuousGroundProof(
                    require_terminal=True,
                    state_max_age_sec=10.0,
                    extended_max_age_sec=10.0,
                    status_max_age_sec=10.0,
                    max_span_sec=2.0,
                    stable_sec=1.0,
                )
                self._observe_safe(proof, status=status)
                result = proof.evaluate(0.0)
                self.assertFalse(result.safe_now)
                self.assertIn(expected_reason, result.diagnostics["reasons"])

    def test_rejects_unsafe_vehicle_state(self):
        cases = (
            (False, False, 1, "mavros_disconnected"),
            (True, True, 1, "vehicle_armed"),
            (True, False, 2, "vehicle_not_on_ground"),
        )
        for connected, armed, landed_state, reason in cases:
            with self.subTest(reason=reason):
                proof = ContinuousGroundProof(
                    require_terminal=False,
                    state_max_age_sec=2.0,
                    extended_max_age_sec=2.0,
                    max_span_sec=2.0,
                    stable_sec=1.0,
                )
                proof.observe_state(
                    connected=connected, armed=armed, received_at=0.0
                )
                proof.observe_extended_state(
                    landed_state=landed_state, received_at=0.0
                )
                proof.observe_status(
                    data=self._status("WAIT_READY"), received_at=0.0
                )
                result = proof.evaluate(0.0)
                self.assertFalse(result.safe_now)
                self.assertIn(reason, result.diagnostics["reasons"])

    def test_rejects_invalid_wall_clock_configuration_and_samples(self):
        with self.assertRaises(ValueError):
            ContinuousGroundProof(
                require_terminal=False, state_max_age_sec=0.0
            )
        with self.assertRaises(ValueError):
            ContinuousGroundProof(require_terminal="false")
        proof = ContinuousGroundProof(require_terminal=False)
        for received_at in (float("nan"), -1.0, True, "1.0"):
            with self.subTest(received_at=received_at), self.assertRaises(ValueError):
                proof.observe_state(
                    connected=True, armed=False, received_at=received_at
                )
        with self.assertRaises(ValueError):
            proof.observe_state(connected=1, armed=False, received_at=0.0)
        with self.assertRaises(ValueError):
            proof.observe_extended_state(landed_state=True, received_at=0.0)

    def test_requires_multiple_live_samples_from_each_required_topic(self):
        proof = ContinuousGroundProof(
            require_terminal=True,
            state_max_age_sec=10.0,
            extended_max_age_sec=10.0,
            status_max_age_sec=10.0,
            max_span_sec=6.0,
            stable_sec=1.0,
            minimum_samples=2,
        )
        proof.observe_state(connected=True, armed=False, received_at=0.0)
        proof.observe_extended_state(landed_state=1, received_at=0.0)
        proof.observe_status(data=self._status(), received_at=0.0)
        first = proof.evaluate(1.0)
        self.assertFalse(first.safe_now)
        self.assertIn("insufficient_samples_state", first.diagnostics["reasons"])
        self._observe_safe(proof, received_at=1.0)
        self.assertTrue(proof.evaluate(2.0).passed)


if __name__ == "__main__":
    unittest.main()
