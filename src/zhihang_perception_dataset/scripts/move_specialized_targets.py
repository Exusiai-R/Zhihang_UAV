#!/usr/bin/env python3
"""Move only team-owned clones on repeatable collection-only trajectories."""

import math
import time
from typing import Dict, Tuple

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetLinkState, SetModelState


AUTHORIZATION = "GENERATE_DATASET_ONLY"
PREFIX = "team_dataset_"


def _pose(response) -> Tuple[float, float, float, Tuple[float, float, float, float]]:
    p = response.link_state.pose.position
    q = response.link_state.pose.orientation
    return p.x, p.y, p.z, (q.x, q.y, q.z, q.w)


class SpecializedTargetMotion:
    """Small, bounded motions for realistic development-only image sequences."""

    def __init__(self):
        rospy.init_node("zhihang_specialized_target_motion")
        if rospy.get_param("~dataset_motion_authorization", "") != AUTHORIZATION:
            raise RuntimeError("collection-only motion authorization is required")
        self.profile = str(rospy.get_param("~motion_profile", "suv_red_patrol"))
        if self.profile != "suv_red_patrol":
            raise ValueError("unsupported motion profile: {}".format(self.profile))
        self.rate_hz = float(rospy.get_param("~rate_hz", 2.0))
        if not 0.5 <= self.rate_hz <= 10.0:
            raise ValueError("rate_hz must be in [0.5, 10]")
        rospy.wait_for_service("/gazebo/get_link_state", timeout=30.0)
        rospy.wait_for_service("/gazebo/set_model_state", timeout=30.0)
        self.get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        self.set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self.bases: Dict[str, Tuple[float, float, float, Tuple[float, float, float, float]]] = {}
        self._wait_for_clones()

    def _wait_for_clones(self) -> None:
        # Gazebo can advance simulation time far faster than wall time during
        # startup. Clone spawning is a wall-clock operation, so using /clock
        # here can create a false timeout before the collector is ready.
        deadline = time.monotonic() + 90.0
        names = ("suv_camo", "person_red")
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            found = {}
            for kind in names:
                response = self.get_link(PREFIX + kind + "::link", "world")
                if response.success:
                    found[kind] = _pose(response)
            if len(found) == len(names):
                self.bases = found
                rospy.loginfo("specialized target motion initialized")
                return
            rospy.sleep(0.25)
        raise RuntimeError("team dataset clone links did not become available")

    @staticmethod
    def _state(name: str, position, quaternion) -> ModelState:
        model = PREFIX + name
        if not model.startswith(PREFIX):
            raise RuntimeError("refusing to move non-team model")
        state = ModelState(model_name=model, reference_frame="world")
        state.pose.position.x, state.pose.position.y, state.pose.position.z = position
        state.pose.orientation.x, state.pose.orientation.y = quaternion[0], quaternion[1]
        state.pose.orientation.z, state.pose.orientation.w = quaternion[2], quaternion[3]
        return state

    def run(self) -> None:
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            t = rospy.Time.now().to_sec()
            sx, sy, sz, sq = self.bases["suv_camo"]
            # SUV: slow figure-eight, bounded inside a 3 m by 2 m patch.
            suv = (sx + 3.0 * math.sin(0.16 * t),
                   sy + 2.0 * math.sin(0.32 * t), sz)
            px, py, pz, pq = self.bases["person_red"]
            # Person: walking-like lateral path with a different period.
            person = (px + 1.5 * math.sin(0.55 * t),
                      py + 3.5 * math.sin(0.19 * t), pz)
            for name, position, quaternion in (("suv_camo", suv, sq), ("person_red", person, pq)):
                result = self.set_state(self._state(name, position, quaternion))
                if not result.success:
                    raise RuntimeError("failed to move {}: {}".format(name, result.status_message))
            rate.sleep()


if __name__ == "__main__":
    SpecializedTargetMotion().run()
