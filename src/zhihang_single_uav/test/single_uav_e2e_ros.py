#!/usr/bin/env python3
"""Black-box qualification of the authorized single-UAV ROS process."""

import json
from pathlib import Path
import threading
import time
import unittest

import rospy
import rostest
from mavros_msgs.msg import ExtendedState, State
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from zhihang_perception_msgs.msg import PipelineHealth
from zhihang_single_uav.qualification import evaluate_qualification


class SingleUavEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lock = threading.RLock()
        self.observed_states = []
        self.vehicle_state = None
        self.extended_state = None
        self.status = None
        self.pipeline_ready = None
        self.saw_degraded_arm_ack_hold = False
        self.flight_log_root = Path(str(rospy.get_param("~flight_log_root")))
        rospy.Subscriber(
            "/team/single_uav_e2e/mission_state",
            String,
            self._mission_state_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/team/single_uav_e2e/status",
            String,
            self._status_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/standard_vtol_0/mavros/state",
            State,
            self._vehicle_state_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/standard_vtol_0/mavros/extended_state",
            ExtendedState,
            self._extended_state_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/team/perception/uav0/pipeline_ready",
            Bool,
            self._pipeline_ready_cb,
            queue_size=10,
        )
        rospy.Subscriber(
            "/team/perception/uav0/pipeline_health",
            PipelineHealth,
            self._pipeline_health_cb,
            queue_size=10,
        )

    def _mission_state_cb(self, msg: String) -> None:
        with self.lock:
            if not self.observed_states or self.observed_states[-1] != msg.data:
                self.observed_states.append(msg.data)

    def _status_cb(self, msg: String) -> None:
        try:
            decoded = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        with self.lock:
            self.status = decoded

    def _pipeline_ready_cb(self, msg: Bool) -> None:
        with self.lock:
            self.pipeline_ready = bool(msg.data)

    def _pipeline_health_cb(self, msg: PipelineHealth) -> None:
        try:
            reason = json.loads(msg.reason)
        except (TypeError, ValueError):
            reason = {}
        with self.lock:
            if (
                msg.state == PipelineHealth.STATE_DEGRADED
                and reason.get("mission_state") == "ARM_ACK_HOLD"
            ):
                self.saw_degraded_arm_ack_hold = True

    def _vehicle_state_cb(self, msg: State) -> None:
        with self.lock:
            self.vehicle_state = msg

    def _extended_state_cb(self, msg: ExtendedState) -> None:
        with self.lock:
            self.extended_state = msg

    def _wait_until(self, predicate, timeout: float, message: str) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and not rospy.is_shutdown():
            if predicate():
                return
            time.sleep(0.02)
        with self.lock:
            status = self.status
            states = list(self.observed_states)
            vehicle = self.vehicle_state
            extended = self.extended_state
        self.fail(
            "{}; status={!r}, states={!r}, vehicle={!r}, extended={!r}".format(
                message, status, states, vehicle, extended
            )
        )

    def test_mission_completes_lands_disarms_and_records(self) -> None:
        def preflight_stable():
            with self.lock:
                return bool(
                    self.status
                    and self.status.get("state") == "WAIT_READY"
                    and self.status.get("preflight_ready")
                    and self.status.get("preflight_stable_sec", 0.0) >= 0.25
                    and self.status.get("health", {}).get("interface_ok")
                    and self.status.get("health", {}).get("watchdog_ok")
                    and self.status.get("health", {}).get("pipeline_health_ok")
                    and self.status.get("health", {}).get("pipeline_health_state")
                    == "READY"
                )

        self._wait_until(preflight_stable, 8.0, "authorized preflight never stabilized")
        rospy.wait_for_service("/team/single_uav_e2e/start", timeout=3.0)
        response = rospy.ServiceProxy("/team/single_uav_e2e/start", Trigger)()
        self.assertTrue(response.success, response.message)

        self._wait_until(
            lambda: self._latest_mission_state() == "COMPLETE",
            15.0,
            "mission did not reach COMPLETE",
        )
        self._wait_until(self._landed_and_disarmed, 2.0, "terminal vehicle state is unsafe")

        with self.lock:
            observed = list(self.observed_states)
            saw_degraded_arm_ack_hold = self.saw_degraded_arm_ack_hold
        for required in (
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
        ):
            self.assertIn(required, observed, "missing mission state {}".format(required))
        self.assertLess(observed.index("TAKEOFF"), observed.index("MISSION"))
        self.assertLess(observed.index("LANDING"), observed.index("DISARMING"))
        self.assertLess(observed.index("DISARMING"), observed.index("COMPLETE"))
        self.assertTrue(
            saw_degraded_arm_ack_hold,
            "the delayed-ack ROS test never observed DEGRADED health in ARM_ACK_HOLD",
        )

        summary_path = self._wait_for_summary(3.0)
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        self.assertEqual(summary.get("event_type"), "terminal_summary")
        self.assertEqual(summary.get("state"), "COMPLETE")
        self.assertFalse(summary.get("armed"))
        self.assertTrue(summary.get("landed"))

        events_path = summary_path.parent / "flight_events.jsonl"
        self.assertTrue(events_path.is_file())
        with events_path.open("r", encoding="utf-8") as handle:
            events = [json.loads(line) for line in handle if line.strip()]
        self.assertTrue(any(event.get("state") == "TAKEOFF" for event in events))
        self.assertTrue(any(event.get("state") == "COMPLETE" for event in events))
        self.assertTrue(
            any(
                event.get("command") == "ARM"
                and event.get("disposition") == "publish"
                for event in events
            )
        )
        self.assertEqual(
            sum(
                event.get("command") == "ARM"
                and event.get("disposition") == "publish"
                for event in events
            ),
            1,
            "more than one actual ARM publication was recorded",
        )
        self.assertTrue(
            any(
                event.get("command") == "DISARM"
                and event.get("disposition") == "publish"
                for event in events
            )
        )
        qualification = evaluate_qualification(summary, events)
        self.assertTrue(
            qualification.passed,
            "machine-readable qualification failed: {}".format(
                "; ".join(qualification.failures)
            ),
        )

    def _latest_mission_state(self):
        with self.lock:
            return self.observed_states[-1] if self.observed_states else None

    def _landed_and_disarmed(self) -> bool:
        with self.lock:
            return bool(
                self.vehicle_state is not None
                and not self.vehicle_state.armed
                and self.extended_state is not None
                and self.extended_state.landed_state
                == ExtendedState.LANDED_STATE_ON_GROUND
            )

    def _wait_for_summary(self, timeout: float) -> Path:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            candidates = list(self.flight_log_root.glob("*/mission_summary.json"))
            if len(candidates) == 1 and candidates[0].stat().st_size > 0:
                return candidates[0]
            time.sleep(0.02)
        self.fail("recorder did not atomically write one terminal summary below {}".format(
            self.flight_log_root
        ))


if __name__ == "__main__":
    rospy.init_node("test_single_uav_e2e", anonymous=True)
    rostest.rosrun(
        "zhihang_single_uav",
        "single_uav_e2e",
        SingleUavEndToEndTest,
    )
