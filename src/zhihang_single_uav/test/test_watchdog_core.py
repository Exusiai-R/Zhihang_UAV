#!/usr/bin/env python3

import unittest

from zhihang_single_uav.watchdog_core import SafetyWatchdog, WatchdogPhase


class SafetyWatchdogTest(unittest.TestCase):
    def test_following_counts_as_active_mission_heartbeat(self) -> None:
        watchdog = SafetyWatchdog(
            heartbeat_timeout=1.0, land_delay=2.0, retry_interval=0.5)
        watchdog.observe_heartbeat(0.0, "FOLLOWING")
        self.assertTrue(watchdog.ever_active)
        self.assertFalse(
            watchdog.update(0.5, armed=True, mode="OFFBOARD").tripped)

    def test_restart_in_every_fleet_airborne_hold_state_still_trips(self):
        for state in ("HOLDING", "RETURN_TO_HOLD", "WAIT_LAND_CLEARANCE"):
            with self.subTest(state=state):
                watchdog = SafetyWatchdog(
                    heartbeat_timeout=1.0,
                    land_delay=5.0,
                    retry_interval=1.0,
                )
                watchdog.observe_heartbeat(0.0, state)
                output = watchdog.update(
                    1.01, armed=True, mode="OFFBOARD"
                )
                self.assertTrue(output.tripped)
                self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
                self.assertEqual(output.action, "AUTO.LOITER")

    def setUp(self) -> None:
        self.watchdog = SafetyWatchdog(
            heartbeat_timeout=1.0,
            land_delay=5.0,
            retry_interval=0.5,
        )

    def test_never_active_mission_never_requests_a_mode(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "WAIT_READY")
        output = self.watchdog.update(100.0, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.MONITORING)
        self.assertIsNone(output.action)

    def test_active_heartbeat_timeout_latches_loiter_then_land(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "MISSION")
        self.assertIsNone(self.watchdog.update(0.9, True, "OFFBOARD").action)

        output = self.watchdog.update(1.1, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertEqual(output.action, "AUTO.LOITER")

        self.watchdog.observe_heartbeat(1.2, "MISSION")
        output = self.watchdog.update(1.3, True, "AUTO.LOITER")
        self.assertTrue(output.tripped)
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertIsNone(output.action)

        output = self.watchdog.update(6.2, True, "AUTO.LOITER")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LAND)
        self.assertEqual(output.action, "AUTO.LAND")

    def test_known_disarmed_vehicle_terminates_without_mode_request(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "TAKEOFF")
        output = self.watchdog.update(1.1, False, "")
        self.assertEqual(output.phase, WatchdogPhase.TERMINAL)
        self.assertIsNone(output.action)

    def test_arm_ack_hold_activates_heartbeat_supervision(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "ARM_ACK_HOLD")
        output = self.watchdog.update(1.1, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertEqual(output.action, "AUTO.LOITER")

    def test_mode_requests_are_rate_limited(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "MISSION")
        self.assertEqual(
            self.watchdog.update(1.1, True, "OFFBOARD").action,
            "AUTO.LOITER",
        )
        self.assertIsNone(self.watchdog.update(1.2, True, "OFFBOARD").action)
        self.assertEqual(
            self.watchdog.update(1.7, True, "OFFBOARD").action,
            "AUTO.LOITER",
        )

    def test_terminal_mission_state_while_armed_trips_immediately(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "MISSION")
        self.watchdog.observe_heartbeat(0.1, "ABORTED")
        output = self.watchdog.update(0.1, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertEqual(output.action, "AUTO.LOITER")

    def test_explicit_failsafe_uses_wall_clock_even_with_fresh_heartbeat(self) -> None:
        self.watchdog.observe_heartbeat(0.0, "MISSION")
        self.watchdog.observe_heartbeat(0.1, "FAILSAFE_LATCHED")
        output = self.watchdog.update(0.1, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertEqual(output.action, "AUTO.LOITER")
        output = self.watchdog.update(5.2, True, "AUTO.LOITER")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LAND)
        self.assertEqual(output.action, "AUTO.LAND")

    def test_emergency_state_and_telemetry_loss_trip_without_waiting_for_heartbeat(self) -> None:
        emergency = SafetyWatchdog(1.0, 5.0, 0.5)
        emergency.observe_heartbeat(0.0, "EMERGENCY_LAND")
        output = emergency.update(0.0, True, "OFFBOARD")
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LAND)
        self.assertEqual(output.action, "AUTO.LAND")

        telemetry = SafetyWatchdog(1.0, 5.0, 0.5)
        telemetry.observe_heartbeat(0.0, "MISSION")
        output = telemetry.update(
            0.1, None, "", telemetry_healthy=False
        )
        self.assertEqual(output.phase, WatchdogPhase.TRIPPED_LOITER)
        self.assertEqual(output.action, "AUTO.LOITER")


if __name__ == "__main__":
    unittest.main()
