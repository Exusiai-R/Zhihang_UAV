#!/usr/bin/env python3

import time
import unittest

import rosgraph
import rospy
import rostest
from std_srvs.srv import Trigger
from zhihang_fleet_msgs.msg import FleetProgress


class FleetControlDefaultRosTest(unittest.TestCase):
    def test_default_launch_is_observable_but_cannot_dispatch(self):
        progress = rospy.wait_for_message(
            "/team/fleet/progress", FleetProgress, timeout=8.0
        )
        self.assertFalse(progress.authorized)
        self.assertFalse(progress.started)
        self.assertEqual(progress.phase, "DISABLED")
        self.assertEqual(list(progress.takeoff_order), [1, 0, 2])
        self.assertEqual(list(progress.landing_order), [1, 0, 2])

        rospy.wait_for_service("/team/fleet/start", timeout=3.0)
        start_time = time.monotonic()
        start = rospy.ServiceProxy("/team/fleet/start", Trigger)()
        elapsed = time.monotonic() - start_time
        self.assertFalse(start.success)
        self.assertIn("authorization", start.message)
        # If the node tried a per-UAV service this would wait for its configured
        # two-second timeout.  The fail-closed path must return locally.
        self.assertLess(elapsed, 0.75)

        returned = rospy.ServiceProxy("/team/fleet/return_home", Trigger)()
        self.assertFalse(returned.success)

        publishers, _, services = rosgraph.Master(rospy.get_name()).getSystemState()
        node_publishers = {
            topic for topic, nodes in publishers if "/zhihang_fleet_control" in nodes
        }
        self.assertTrue(
            node_publishers.issubset({"/rosout", "/team/fleet/progress"}),
            node_publishers,
        )
        node_services = {
            service for service, nodes in services if "/zhihang_fleet_control" in nodes
        }
        self.assertEqual(
            node_services,
            {
                "/team/fleet/start",
                "/team/fleet/return_home",
                "/zhihang_fleet_control/get_loggers",
                "/zhihang_fleet_control/set_logger_level",
            },
        )


if __name__ == "__main__":
    rospy.init_node("fleet_control_default_contract_test")
    rostest.rosrun(
        "zhihang_fleet_manager",
        "fleet_control_default_contract",
        FleetControlDefaultRosTest,
    )
