#!/usr/bin/env python3

import importlib.util
from pathlib import Path
import subprocess
import threading
import time
import unittest
from unittest.mock import patch


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "safety_watchdog_adapter",
    str(PACKAGE_ROOT / "scripts" / "safety_watchdog_node.py"),
)
ADAPTER = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(ADAPTER)
NODE = ADAPTER.SafetyWatchdogNode


class WatchdogNodeUnitTest(unittest.TestCase):
    @staticmethod
    def _node():
        node = object.__new__(NODE)
        node.lock = threading.RLock()
        node.mode_calls_in_flight = set()
        node.vehicle_ns = "/standard_vtol_0"
        node.mode_call_timeout = 0.1
        return node

    @staticmethod
    def _wait_idle(node, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with node.lock:
                if not node.mode_calls_in_flight:
                    return
            time.sleep(0.005)
        raise AssertionError("watchdog mode worker did not finish")

    def test_mode_rpc_uses_killable_bounded_subprocess(self):
        node = self._node()
        timeout = subprocess.TimeoutExpired("rosservice", node.mode_call_timeout)
        with patch.object(ADAPTER.subprocess, "run", side_effect=timeout) as run:
            node._request_mode_async("AUTO.LOITER")
            self._wait_idle(node)
        command = run.call_args.args[0]
        self.assertEqual(command[:3], (
            "rosservice", "call", "/standard_vtol_0/mavros/set_mode"
        ))
        self.assertEqual(run.call_args.kwargs["timeout"], 0.1)
        self.assertTrue(run.call_args.kwargs["start_new_session"])

    def test_unknown_mode_is_refused_without_starting_a_worker(self):
        node = self._node()
        with patch.object(ADAPTER.subprocess, "run") as run:
            node._request_mode_async("OFFBOARD")
        run.assert_not_called()
        self.assertEqual(node.mode_calls_in_flight, set())


if __name__ == "__main__":
    unittest.main()
