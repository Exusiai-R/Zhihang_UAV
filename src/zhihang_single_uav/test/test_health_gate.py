#!/usr/bin/env python3

import math
import unittest

from zhihang_single_uav.health_gate import DependencyHealthGate


class DependencyHealthGateTest(unittest.TestCase):
    def make_gate(self):
        return DependencyHealthGate(
            ("runtime", "localizer", "fusion"),
            freshness_timeout_sec=2.0,
            preflight_stable_sec=1.0,
            flight_grace_sec=0.75,
        )

    @staticmethod
    def observe_all(gate, now, ready=True):
        for name in ("runtime", "localizer", "fusion"):
            gate.observe(name, ready, now)

    def test_constructor_rejects_invalid_contract(self):
        invalid_dependencies = ((), ("runtime", "runtime"), ("",), "runtime")
        for dependencies in invalid_dependencies:
            with self.subTest(dependencies=dependencies):
                with self.assertRaises(ValueError):
                    DependencyHealthGate(dependencies, 1.0, 1.0, 1.0)

        for parameter in (0.0, -1.0, math.inf, math.nan, True, "1"):
            with self.subTest(parameter=parameter):
                with self.assertRaises(ValueError):
                    DependencyHealthGate(("runtime",), parameter, 1.0, 1.0)
                with self.assertRaises(ValueError):
                    DependencyHealthGate(("runtime",), 1.0, parameter, 1.0)
                with self.assertRaises(ValueError):
                    DependencyHealthGate(("runtime",), 1.0, 1.0, parameter)

    def test_preflight_requires_every_dependency_fresh_and_stable(self):
        gate = self.make_gate()
        initial = gate.snapshot(0.0)
        self.assertFalse(initial.healthy)
        self.assertFalse(initial.raw_ready)
        self.assertIn("missing", initial.reason)

        gate.observe("runtime", True, 0.1)
        gate.observe("localizer", True, 0.1)
        partial = gate.snapshot(0.1)
        self.assertFalse(partial.raw_ready)

        gate.observe("fusion", True, 0.2)
        warming = gate.snapshot(1.19)
        self.assertTrue(warming.raw_ready)
        self.assertFalse(warming.preflight_ready)
        self.assertAlmostEqual(warming.stable_for_sec, 0.99)

        ready = gate.snapshot(1.2)
        self.assertTrue(ready.raw_ready)
        self.assertTrue(ready.preflight_ready)
        self.assertTrue(ready.healthy)
        self.assertEqual(ready.reason, "ready")

    def test_false_or_stale_dependency_resets_preflight_window(self):
        gate = self.make_gate()
        self.observe_all(gate, 0.0)
        self.assertTrue(gate.snapshot(1.0).preflight_ready)

        gate.observe("fusion", False, 1.1)
        failed = gate.snapshot(1.1)
        self.assertFalse(failed.raw_ready)
        self.assertFalse(failed.healthy)
        self.assertIn("fusion:not_ready", failed.reason)

        gate.observe("fusion", True, 1.2)
        gate.observe("runtime", True, 1.2)
        gate.observe("localizer", True, 1.2)
        self.assertFalse(gate.snapshot(2.19).preflight_ready)
        self.assertTrue(gate.snapshot(2.2).preflight_ready)

        # Refreshing one dependency after its previous heartbeat expired starts
        # a new continuous-ready interval rather than preserving old stability.
        gate.observe("runtime", True, 3.3)
        gate.observe("localizer", True, 3.3)
        stale = gate.snapshot(3.3)
        self.assertFalse(stale.raw_ready)
        self.assertIn("fusion:stale", stale.reason)
        gate.observe("fusion", True, 3.4)
        self.assertFalse(gate.snapshot(4.39).preflight_ready)
        self.assertTrue(gate.snapshot(4.4).preflight_ready)

    def test_in_flight_failure_gets_bounded_grace_and_recovers(self):
        gate = self.make_gate()
        self.observe_all(gate, 0.0)
        self.assertTrue(gate.snapshot(1.0, in_flight=True).healthy)

        gate.observe("runtime", False, 1.1)
        transient = gate.snapshot(1.84, in_flight=True)
        self.assertFalse(transient.raw_ready)
        self.assertTrue(transient.in_grace)
        self.assertTrue(transient.healthy)
        self.assertAlmostEqual(transient.unhealthy_for_sec, 0.74)

        expired = gate.snapshot(1.85, in_flight=True)
        self.assertFalse(expired.in_grace)
        self.assertFalse(expired.healthy)

        gate.observe("runtime", True, 1.9)
        recovered = gate.snapshot(1.9, in_flight=True)
        self.assertTrue(recovered.raw_ready)
        self.assertTrue(recovered.healthy)
        self.assertIsNone(recovered.unhealthy_for_sec)
        # Recovery is immediate in flight but must earn a new preflight window.
        self.assertFalse(recovered.preflight_ready)

    def test_staleness_grace_begins_at_expiry_not_snapshot_time(self):
        gate = self.make_gate()
        self.observe_all(gate, 0.0)

        within_grace = gate.snapshot(2.74, in_flight=True)
        self.assertFalse(within_grace.raw_ready)
        self.assertTrue(within_grace.in_grace)
        self.assertAlmostEqual(within_grace.unhealthy_for_sec, 0.74)

        expired = gate.snapshot(2.75, in_flight=True)
        self.assertFalse(expired.healthy)
        self.assertFalse(expired.in_grace)

    def test_backwards_time_latches_immediate_fail_closed_fault(self):
        gate = self.make_gate()
        self.observe_all(gate, 10.0)
        self.assertTrue(gate.snapshot(11.0, in_flight=True).healthy)

        fault = gate.snapshot(10.5, in_flight=True)
        self.assertTrue(fault.faulted)
        self.assertFalse(fault.raw_ready)
        self.assertFalse(fault.in_grace)
        self.assertFalse(fault.healthy)
        self.assertIn("moved backwards", fault.reason)

        self.observe_all(gate, 12.0)
        self.assertTrue(gate.faulted)
        self.assertFalse(gate.snapshot(12.0, in_flight=True).healthy)

    def test_malformed_runtime_samples_latch_fault(self):
        cases = (
            lambda gate: gate.observe("unknown", True, 0.0),
            lambda gate: gate.observe("runtime", 1, 0.0),
            lambda gate: gate.observe("runtime", True, math.nan),
            lambda gate: gate.snapshot(0.0, in_flight="yes"),
        )
        for operation in cases:
            with self.subTest(operation=operation):
                gate = self.make_gate()
                operation(gate)
                snapshot = gate.snapshot(0.1, in_flight=True)
                self.assertTrue(snapshot.faulted)
                self.assertFalse(snapshot.healthy)
                self.assertFalse(snapshot.in_grace)

    def test_snapshot_exposes_deterministic_dependency_status(self):
        gate = self.make_gate()
        gate.observe("runtime", True, 1.0)
        gate.observe("localizer", False, 1.1)
        snapshot = gate.snapshot(1.5)

        self.assertEqual(
            tuple(item.name for item in snapshot.dependencies),
            ("runtime", "localizer", "fusion"),
        )
        by_name = {item.name: item for item in snapshot.dependencies}
        self.assertTrue(by_name["runtime"].ready)
        self.assertTrue(by_name["runtime"].fresh)
        self.assertAlmostEqual(by_name["runtime"].age_sec, 0.5)
        self.assertFalse(by_name["localizer"].ready)
        self.assertTrue(by_name["localizer"].fresh)
        self.assertIsNone(by_name["fusion"].received_at)
        self.assertFalse(by_name["fusion"].fresh)


if __name__ == "__main__":
    unittest.main()
