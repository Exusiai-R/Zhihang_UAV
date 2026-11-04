#!/usr/bin/env python3

import threading
import time
import unittest

import rospy
import rostest
from mavros_msgs.msg import State
from mavros_msgs.srv import SetMode, SetModeResponse
from std_msgs.msg import Bool, String


class WatchdogFailoverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lock = threading.Lock()
        self.requests = []
        self.service = rospy.Service(
            "/standard_vtol_0/mavros/set_mode", SetMode, self._set_mode
        )
        self.heartbeat_pub = rospy.Publisher(
            "/team/single_uav/mission_state", String, queue_size=1, latch=True
        )
        self.state_pub = rospy.Publisher(
            "/standard_vtol_0/mavros/state", State, queue_size=1, latch=True
        )

    def _set_mode(self, request):
        with self.lock:
            self.requests.append(request.custom_mode)
        return SetModeResponse(mode_sent=True)

    def test_stale_active_heartbeat_requests_loiter_then_land(self) -> None:
        deadline = time.monotonic() + 5.0
        while self.heartbeat_pub.get_num_connections() == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertGreater(self.heartbeat_pub.get_num_connections(), 0)
        self.state_pub.publish(State(connected=True, armed=True, mode="OFFBOARD"))

        for _ in range(5):
            self.heartbeat_pub.publish(String(data="MISSION"))
            time.sleep(0.05)

        deadline = time.monotonic() + 5.0
        modes = []
        while time.monotonic() < deadline:
            with self.lock:
                modes = list(self.requests)
            if "AUTO.LOITER" in modes and "AUTO.LAND" in modes:
                break
            time.sleep(0.05)
        self.assertIn("AUTO.LOITER", modes)
        self.assertIn("AUTO.LAND", modes)
        self.assertLess(modes.index("AUTO.LOITER"), modes.index("AUTO.LAND"))

        self.state_pub.publish(State(connected=True, armed=False, mode="AUTO.LAND"))
        time.sleep(0.2)

        tripped = rospy.wait_for_message(
            "/team/single_uav/watchdog/tripped", Bool, timeout=3.0
        )
        self.assertTrue(tripped.data)
        ready = rospy.wait_for_message(
            "/team/single_uav/watchdog/ready", Bool, timeout=3.0
        )
        self.assertFalse(ready.data)


if __name__ == "__main__":
    rospy.init_node("test_watchdog_failover", anonymous=True)
    rostest.rosrun(
        "zhihang_single_uav",
        "watchdog_failover",
        WatchdogFailoverTest,
    )
