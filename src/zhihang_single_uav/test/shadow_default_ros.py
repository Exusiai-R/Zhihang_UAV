#!/usr/bin/env python3

import json
import unittest

import rosgraph
import rospy
import rostest
from std_msgs.msg import String
from std_srvs.srv import Trigger


NODE = "/zhihang_single_uav"
BASE = "/xtdrone/standard_vtol_0"
CONTROL_TOPICS = tuple(
    BASE + suffix
    for suffix in (
        "/cmd_pose_flu",
        "/cmd_pose_enu",
        "/cmd_vel_flu",
        "/cmd_vel_enu",
        "/cmd_accel_flu",
        "/cmd_accel_enu",
        "/cmd",
    )
)


class ShadowDefaultTest(unittest.TestCase):
    def test_default_registers_no_official_control_publisher(self) -> None:
        rospy.wait_for_service("/team/single_uav/start", timeout=8.0)
        status = rospy.wait_for_message(
            "/team/single_uav/status", String, timeout=8.0
        )
        self.assertFalse(json.loads(status.data)["control_authorized"])
        response = rospy.ServiceProxy("/team/single_uav/start", Trigger)()
        self.assertFalse(response.success)

        publishers, _subscribers, services = rosgraph.Master(
            rospy.get_name()
        ).getSystemState()
        publisher_map = dict(publishers)
        for topic in CONTROL_TOPICS:
            self.assertNotIn(NODE, publisher_map.get(topic, []))

        owned = {topic for topic, nodes in publishers if NODE in nodes}
        allowed = {
            "/rosout",
            "/team/single_uav/shadow_cmd_pose_enu",
            "/team/single_uav/mission_state",
            "/team/single_uav/status",
        }
        self.assertTrue(owned <= allowed, "unexpected publishers: " + repr(owned - allowed))

        service_map = dict(services)
        for suffix in ("stage_plan", "commit_plan", "release", "directive"):
            self.assertNotIn(
                NODE,
                service_map.get("/team/uav0/fleet/" + suffix, []),
                "default launch exposed fleet service " + suffix,
            )
        self.assertNotIn(NODE, publisher_map.get("/team/uav0/fleet/status", []))


if __name__ == "__main__":
    rospy.init_node("test_shadow_default_graph", anonymous=True)
    rostest.rosrun(
        "zhihang_single_uav",
        "shadow_default_graph",
        ShadowDefaultTest,
    )
