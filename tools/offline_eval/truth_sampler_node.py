#!/usr/bin/env python3
"""Offline-only, throttled aggregation of Gazebo target truth.

This executable is intentionally outside every production ROS package.  It is
the only P2 component that reads ``/gazebo/model_states`` and it cannot start
without the exact offline-evaluation token.
"""

import sys
import threading
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import rospy
from gazebo_msgs.msg import ModelStates

from zhihang_offline_eval.guard import AUTHORIZATION_TOKEN
from zhihang_offline_eval.truth_cache import TruthPoseCache


DEFAULT_TARGETS = (
    "prius_hybrid", "car_lexus", "car_opel", "person_white",
    "prius_hybrid_camo", "fire_truck", "suv_camo", "person_red",
)


class OfflineTruthSampler:
    def __init__(self) -> None:
        if rospy.get_param("~offline_truth_authorization", "") != AUTHORIZATION_TOKEN:
            raise RuntimeError("offline truth sampler authorization failed")
        names = rospy.get_param("~target_names", list(DEFAULT_TARGETS))
        if not isinstance(names, list):
            raise ValueError("target_names must be a list")
        self.cache = TruthPoseCache(names)
        self.lock = threading.Lock()
        self.publisher = rospy.Publisher(
            "/team/offline_eval/target_truth", ModelStates, queue_size=1,
        )
        rospy.Subscriber(
            "/gazebo/model_states", ModelStates, self._callback,
            queue_size=1, tcp_nodelay=True,
        )
        rate_hz = float(rospy.get_param("~publish_rate_hz", 20.0))
        if not 1.0 <= rate_hz <= 20.0:
            raise ValueError("publish_rate_hz must be in [1, 20]")
        rospy.Timer(rospy.Duration(1.0 / rate_hz), self._timer)

    def _callback(self, message: ModelStates) -> None:
        with self.lock:
            for name, pose in zip(message.name, message.pose):
                self.cache.update(
                    str(name),
                    (pose.position.x, pose.position.y, pose.position.z),
                    (
                        pose.orientation.x,
                        pose.orientation.y,
                        pose.orientation.z,
                        pose.orientation.w,
                    ),
                )

    def _timer(self, _event) -> None:
        with self.lock:
            rows = self.cache.snapshot()
        if not rows:
            return
        output = ModelStates()
        for row in rows:
            output.name.append(row.name)
            pose = __import__("geometry_msgs.msg", fromlist=["Pose"]).Pose()
            pose.position.x, pose.position.y, pose.position.z = row.position
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = row.orientation
            output.pose.append(pose)
            twist = __import__("geometry_msgs.msg", fromlist=["Twist"]).Twist()
            output.twist.append(twist)
        self.publisher.publish(output)


def main() -> None:
    rospy.init_node("zhihang_offline_truth_sampler")
    OfflineTruthSampler()
    rospy.spin()


if __name__ == "__main__":
    main()
