#!/usr/bin/env python3
"""End-to-end pixel projection check with a team-owned Gazebo marker."""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState, SpawnModel
from geometry_msgs.msg import Pose

from zhihang_perception_dataset import OFFLINE_AUTHORIZATION
from zhihang_perception_dataset.collector import ImageBuffer, quaternion_from_euler


MARKER_SDF = """<sdf version='1.6'><model name='team_calibration_marker'><static>true</static>
<link name='link'><visual name='visual'><geometry><sphere><radius>0.35</radius></sphere></geometry>
<material><ambient>1 0 1 1</ambient><diffuse>1 0 1 1</diffuse></material></visual></link></model></sdf>"""


def state(name, xyz, quaternion=(0, 0, 0, 1)):
    result = ModelState(model_name=name, reference_frame="world")
    result.pose.position.x, result.pose.position.y, result.pose.position.z = xyz
    (result.pose.orientation.x, result.pose.orientation.y,
     result.pose.orientation.z, result.pose.orientation.w) = quaternion
    return result


def main():
    rospy.init_node("zhihang_projection_calibration")
    if rospy.get_param("~offline_truth_authorization", "") != OFFLINE_AUTHORIZATION:
        raise RuntimeError("offline dataset authorization token is required")
    output = Path(rospy.get_param("~output"))
    images = ImageBuffer(rospy.get_param("~image_topic", "/team/dataset/camera/image_raw"))
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=60.0)
    rospy.wait_for_service("/gazebo/set_model_state", timeout=60.0)
    spawn = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    move = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
    q_down = quaternion_from_euler(0.0, math.pi / 2.0, 0.0)
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        if move(state("team_capture_camera", (500.0, 0.0, 15.0), q_down)).success:
            break
        rospy.rostime.wallsleep(0.25)
    else:
        raise RuntimeError("failed to place team camera")
    marker_pose = Pose()
    marker_pose.position.x, marker_pose.position.y, marker_pose.position.z = (500.0, 0.0, 0.35)
    response = spawn("team_calibration_marker", MARKER_SDF, "", marker_pose, "world")
    if not response.success and "already exists" not in response.status_message.lower():
        # As with the camera, Classic Gazebo can time out after queueing.  A
        # successful set-state confirms that insertion completed.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if move(state("team_calibration_marker", (500.0, 0.0, 0.35))).success:
                break
            rospy.rostime.wallsleep(0.25)
        else:
            raise RuntimeError(response.status_message)
    rospy.sleep(0.5)
    foreground, stamp = images.after(-1.0)
    if not move(state("team_calibration_marker", (0.0, 0.0, -100.0))).success:
        raise RuntimeError("failed to park calibration marker")
    rospy.sleep(0.5)
    background, _ = images.after(stamp)
    difference = cv2.cvtColor(cv2.absdiff(foreground, background), cv2.COLOR_BGR2GRAY)
    mask = np.asarray(difference > 20, dtype=np.uint8)
    # The official world contains independently moving actors.  The marker is
    # deliberately placed on the optical axis, so exclude unrelated truth
    # changes outside a conservative central gate before taking the centroid.
    gated = np.zeros_like(mask)
    gated[280:440, 560:720] = mask[280:440, 560:720]
    mask = gated
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        raise RuntimeError("calibration marker was not visible")
    observed = (float(xs.mean()), float(ys.mean()))
    expected = (640.0, 360.0)
    error = math.hypot(observed[0] - expected[0], observed[1] - expected[1])
    report = {"expected_pixel": expected, "observed_pixel": observed,
              "projection_error_px": error, "threshold_px": 5.0, "pass": error <= 5.0}
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output.with_name("calibration_foreground.jpg")), foreground)
    cv2.imwrite(str(output.with_name("calibration_difference.png")), mask * 255)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["pass"] else 2)


if __name__ == "__main__":
    main()
