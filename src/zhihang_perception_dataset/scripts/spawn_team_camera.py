#!/usr/bin/env python3
"""Spawn the team-only capture camera and tolerate Gazebo's slow-world timeout."""

from pathlib import Path
import math
import time

import rospy
from gazebo_msgs.srv import GetModelProperties, SpawnModel
from geometry_msgs.msg import Pose

from zhihang_perception_dataset.collector import quaternion_from_euler


def main():
    rospy.init_node("spawn_team_capture_camera")
    sdf_path = Path(rospy.get_param("~sdf"))
    name = rospy.get_param("~model_name", "team_capture_camera")
    pose = Pose()
    pose.position.x = float(rospy.get_param("~x", 500.0))
    pose.position.y = float(rospy.get_param("~y", 0.0))
    pose.position.z = float(rospy.get_param("~z", 20.0))
    q = quaternion_from_euler(0.0, math.pi / 2.0, 0.0)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=60.0)
    rospy.wait_for_service("/gazebo/get_model_properties", timeout=60.0)
    spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    exists = rospy.ServiceProxy("/gazebo/get_model_properties", GetModelProperties)
    response = spawn(name, sdf_path.read_text(), "/team/dataset", pose, "world")
    if response.success:
        return
    # The classic Gazebo factory has a short internal wait and can report a
    # timeout while a large world is still inserting the already queued model.
    wall_deadline = time.monotonic() + 60.0
    while not rospy.is_shutdown() and time.monotonic() <= wall_deadline:
        if exists(name).success:
            rospy.logwarn("camera appeared after factory timeout: %s", response.status_message)
            return
        rospy.rostime.wallsleep(0.25)
    raise RuntimeError("team camera spawn failed: " + response.status_message)


if __name__ == "__main__":
    main()
