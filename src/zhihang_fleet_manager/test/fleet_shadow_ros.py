#!/usr/bin/env python3

import json
import time
import unittest

import rosgraph
import rospy
import rostest
from mavros_msgs.msg import State
from std_msgs.msg import String


class FleetShadowRosTest(unittest.TestCase):
    def setUp(self):
        self.status_publishers = [
            rospy.Publisher(
                "/team/uav{}/status".format(index), String, queue_size=1, latch=True
            )
            for index in range(3)
        ]
        self.state_publishers = [
            rospy.Publisher(
                "/standard_vtol_{}/mavros/state".format(index),
                State,
                queue_size=1,
                latch=True,
            )
            for index in range(3)
        ]

    @staticmethod
    def _status(control_authorized=False):
        return String(
            data=json.dumps(
                {
                    "state": "SHADOW_READY",
                    "control_authorized": control_authorized,
                    "health": {"connected": True, "critical_health": True},
                }
            )
        )

    def _publish_all(self, unsafe_index=None):
        for index in range(3):
            self.status_publishers[index].publish(
                self._status(control_authorized=index == unsafe_index)
            )
            self.state_publishers[index].publish(
                State(connected=True, armed=False, mode="AUTO.LOITER")
            )

    def _wait_status(self, predicate, timeout=8.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline and not rospy.is_shutdown():
            self._publish_all()
            try:
                message = rospy.wait_for_message(
                    "/team/fleet_shadow/status", String, timeout=0.5
                )
                last = json.loads(message.data)
                if predicate(last):
                    return last
            except rospy.ROSException:
                pass
        self.fail("fleet status predicate was not met; last={!r}".format(last))

    def test_monitor_only_health_and_safety_contract(self):
        nominal = self._wait_status(
            lambda payload: payload.get("ready_vehicle_count") == 3
        )
        self.assertEqual(nominal["mode"], "MONITOR_ONLY")
        self.assertFalse(nominal["control_publishers_created"])
        self.assertFalse(nominal["score_publishers_created"])

        assignments = json.loads(
            rospy.wait_for_message(
                "/team/fleet_shadow/assignments", String, timeout=2.0
            ).data
        )
        self.assertFalse(assignments["actionable"])
        self.assertFalse(assignments["planning_enabled"])
        self.assertEqual(assignments["assignments"], [])

        # The official MAVROS State stream is nominally 1 Hz and can pause for
        # more than two seconds under GUI load. Mission status remains fresh
        # while the independently bounded six-second State cache is retained.
        deadline = time.monotonic() + 3.1
        delayed = None
        while time.monotonic() < deadline:
            for publisher in self.status_publishers:
                publisher.publish(self._status())
            delayed = json.loads(
                rospy.wait_for_message(
                    "/team/fleet_shadow/status", String, timeout=1.0
                ).data
            )
        self.assertEqual(delayed["ready_vehicle_count"], 3)
        self.assertTrue(any(row["state_age_sec"] > 2.0 for row in delayed["vehicles"]))

        self.status_publishers[1].publish(self._status(control_authorized=True))
        deadline = time.monotonic() + 5.0
        unsafe = None
        while time.monotonic() < deadline:
            for index in (0, 2):
                self.status_publishers[index].publish(self._status())
            for publisher in self.state_publishers:
                publisher.publish(State(connected=True, armed=False))
            payload = json.loads(
                rospy.wait_for_message(
                    "/team/fleet_shadow/status", String, timeout=1.0
                ).data
            )
            if payload.get("ready_vehicle_count") == 2:
                unsafe = payload
                break
        self.assertIsNotNone(unsafe)
        self.assertTrue(unsafe["vehicles"][1]["shadow_safety_violation"])

        publishers, _, _ = rosgraph.Master(rospy.get_name()).getSystemState()
        fleet_topics = {
            topic
            for topic, nodes in publishers
            if "/zhihang_fleet_shadow" in nodes
        }
        self.assertTrue(
            fleet_topics.issubset(
                {
                    "/rosout",
                    "/team/fleet_shadow/status",
                    "/team/fleet_shadow/assignments",
                }
            ),
            fleet_topics,
        )


if __name__ == "__main__":
    rospy.init_node("fleet_shadow_contract_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_shadow_contract",
        FleetShadowRosTest,
    )
