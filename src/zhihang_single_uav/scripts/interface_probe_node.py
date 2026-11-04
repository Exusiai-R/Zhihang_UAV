#!/usr/bin/env python3
"""Read-only ROS graph probe for the single-UAV interface contract."""

import json
import time

import rosgraph
import rospy
from std_msgs.msg import String


class InterfaceProbe:
    def __init__(self) -> None:
        rospy.init_node("zhihang_single_uav_interface_probe")
        self.vehicle_ns = str(rospy.get_param("~vehicle_ns", "/standard_vtol_0"))
        self.command_ns = str(rospy.get_param("~command_ns", "/xtdrone/standard_vtol_0"))
        self.team_ns = str(rospy.get_param("~team_ns", "/team/single_uav")).rstrip("/")
        if not self.team_ns.startswith("/") or not self.team_ns:
            raise ValueError("team_ns must be a non-empty absolute ROS namespace")
        self.interval = max(0.5, float(rospy.get_param("~interval_sec", 2.0)))
        self.publisher = rospy.Publisher(
            self.team_ns + "/interface_report", String, queue_size=1, latch=True
        )

    def inspect(self) -> dict:
        master = rosgraph.Master(rospy.get_name())
        advertised_types = dict(master.getPublishedTopics("/"))
        publishers, subscribers, _services = master.getSystemState()
        publisher_nodes = {topic: nodes for topic, nodes in publishers}
        subscriber_nodes = {topic: nodes for topic, nodes in subscribers}

        expected_publishers = {
            self.vehicle_ns + "/mavros/state": "mavros_msgs/State",
            self.vehicle_ns + "/mavros/local_position/pose": "geometry_msgs/PoseStamped",
            self.vehicle_ns + "/mavros/extended_state": "mavros_msgs/ExtendedState",
            self.vehicle_ns + "/mavros/setpoint_raw/local": "mavros_msgs/PositionTarget",
            self.vehicle_ns + "/camera/image_raw": "sensor_msgs/Image",
            self.vehicle_ns + "/camera/camera_info": "sensor_msgs/CameraInfo",
        }
        expected_subscribers = {
            self.command_ns + "/cmd_pose_flu": "geometry_msgs/Pose",
            self.command_ns + "/cmd_pose_enu": "geometry_msgs/Pose",
            self.command_ns + "/cmd_vel_flu": "geometry_msgs/Twist",
            self.command_ns + "/cmd_vel_enu": "geometry_msgs/Twist",
            self.command_ns + "/cmd_accel_flu": "geometry_msgs/Twist",
            self.command_ns + "/cmd_accel_enu": "geometry_msgs/Twist",
            self.command_ns + "/cmd": "std_msgs/String",
        }

        checks = {}
        for topic, expected_type in expected_publishers.items():
            actual_type = advertised_types.get(topic)
            checks[topic] = {
                "role": "official_publisher",
                "expected_type": expected_type,
                "actual_type": actual_type,
                "nodes": publisher_nodes.get(topic, []),
                "ok": actual_type == expected_type and bool(publisher_nodes.get(topic)),
            }
        for topic, expected_type in expected_subscribers.items():
            actual_type = advertised_types.get(topic)
            checks[topic] = {
                "role": "official_subscriber",
                "expected_type": expected_type,
                "actual_type": actual_type,
                "nodes": subscriber_nodes.get(topic, []),
                # A subscriber may exist before any publisher advertises the type.
                "ok": bool(subscriber_nodes.get(topic))
                and (actual_type is None or actual_type == expected_type),
            }

        return {
            "vehicle_ns": self.vehicle_ns,
            "command_ns": self.command_ns,
            "all_ok": all(item["ok"] for item in checks.values()),
            "checks": checks,
        }

    def spin(self) -> None:
        while not rospy.is_shutdown():
            try:
                report = self.inspect()
            except Exception as exc:
                report = {"all_ok": False, "error": str(exc)}
            encoded = json.dumps(report, sort_keys=True)
            self.publisher.publish(String(data=encoded))
            if report.get("all_ok"):
                rospy.loginfo_throttle(10.0, "Single-UAV interface contract is ready")
            else:
                rospy.logwarn_throttle(10.0, "Single-UAV interface contract is incomplete")
            time.sleep(self.interval)


if __name__ == "__main__":
    try:
        InterfaceProbe().spin()
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        pass
