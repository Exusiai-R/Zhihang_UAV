#!/usr/bin/env python3
"""Deterministic test-only stand-in for MAVROS and XTDrone's VTOL bridge.

This process intentionally has the exact ROS node name expected by the
production graph guard.  It is launched only by ``single_uav_e2e.test`` and
never imports or writes anything below an official competition workspace.
"""

import math
import threading
import time

import rospy
from geometry_msgs.msg import Pose, PoseStamped, Twist, TwistStamped
from mavros_msgs.msg import ExtendedState, PositionTarget, State
from mavros_msgs.srv import SetMode, SetModeResponse
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Bool, String


class FakeVtolBridge:
    CONTROL_SUFFIX_TYPES = (
        ("/cmd_pose_flu", Pose),
        ("/cmd_pose_enu", Pose),
        ("/cmd_vel_flu", Twist),
        ("/cmd_vel_enu", Twist),
        ("/cmd_accel_flu", Twist),
        ("/cmd_accel_enu", Twist),
    )

    def __init__(self) -> None:
        rospy.init_node("standard_vtol_0_communication")
        self.lock = threading.RLock()
        self.vehicle_ns = str(rospy.get_param("~vehicle_ns", "/standard_vtol_0"))
        self.command_ns = str(rospy.get_param("~command_ns", "/xtdrone/standard_vtol_0"))
        self.sim_step = float(rospy.get_param("~sim_step_sec", 0.05))
        self.wall_step = float(rospy.get_param("~wall_step_sec", 0.02))
        self.linear_speed = float(rospy.get_param("~linear_speed_mps", 6.0))
        self.yaw_speed = float(rospy.get_param("~yaw_speed_rps", 5.0))
        self.arm_ack_delay_wall = float(
            rospy.get_param("~arm_ack_delay_wall_sec", 0.0)
        )
        self.perception_drop_after_arm_wall = float(
            rospy.get_param("~perception_drop_after_arm_wall_sec", 0.0)
        )
        self.perception_drop_duration_wall = float(
            rospy.get_param("~perception_drop_duration_wall_sec", 0.0)
        )
        if min(
            self.arm_ack_delay_wall,
            self.perception_drop_after_arm_wall,
            self.perception_drop_duration_wall,
        ) < 0.0:
            raise ValueError("test delay parameters must be non-negative")

        self.sim_time = 1.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.target = Pose()
        self.target.orientation.w = 1.0
        self.connected = True
        self.armed = False
        self.mode = "MANUAL"
        self.auto_land = False
        self.landed_state = ExtendedState.LANDED_STATE_ON_GROUND
        self.arm_requested_at = None

        self.clock_pub = rospy.Publisher("/clock", Clock, queue_size=1)
        self.state_pub = rospy.Publisher(
            self.vehicle_ns + "/mavros/state", State, queue_size=1
        )
        self.pose_pub = rospy.Publisher(
            self.vehicle_ns + "/mavros/local_position/pose",
            PoseStamped,
            queue_size=1,
        )
        self.velocity_pub = rospy.Publisher(
            self.vehicle_ns + "/mavros/local_position/velocity_local",
            TwistStamped,
            queue_size=1,
        )
        self.extended_pub = rospy.Publisher(
            self.vehicle_ns + "/mavros/extended_state",
            ExtendedState,
            queue_size=1,
        )
        self.camera_info_pub = rospy.Publisher(
            self.vehicle_ns + "/camera/camera_info", CameraInfo, queue_size=1
        )
        # Graph ownership, not flight dynamics, is what the production node
        # verifies on this MAVROS topic.  Still publish a coherent target for
        # diagnostics and to mirror the official bridge contract.
        self.raw_setpoint_pub = rospy.Publisher(
            self.vehicle_ns + "/mavros/setpoint_raw/local",
            PositionTarget,
            queue_size=1,
        )
        self.runtime_ready_pub = rospy.Publisher(
            "/team/perception/uav0/ready", Bool, queue_size=1, latch=True
        )
        self.localizer_ready_pub = rospy.Publisher(
            "/team/localization/uav0/ready", Bool, queue_size=1, latch=True
        )
        self.fusion_ready_pub = rospy.Publisher(
            "/team/fusion/ready", Bool, queue_size=1, latch=True
        )

        self.subscribers = []
        for suffix, message_type in self.CONTROL_SUFFIX_TYPES:
            callback = self._pose_cb if suffix == "/cmd_pose_enu" else self._ignored_motion_cb
            self.subscribers.append(
                rospy.Subscriber(
                    self.command_ns + suffix,
                    message_type,
                    callback,
                    queue_size=1,
                )
            )
        self.subscribers.append(
            rospy.Subscriber(
                self.command_ns + "/cmd", String, self._command_cb, queue_size=3
            )
        )
        self.mode_service = rospy.Service(
            self.vehicle_ns + "/mavros/set_mode", SetMode, self._set_mode
        )

    def _ignored_motion_cb(self, _msg) -> None:
        # Required only so the graph exactly matches the official seven-input
        # XTDrone bridge.  The mission under test exclusively uses pose ENU.
        return

    def _pose_cb(self, msg: Pose) -> None:
        with self.lock:
            self.target = msg

    def _command_cb(self, msg: String) -> None:
        command = msg.data.strip().upper()
        with self.lock:
            if command == "OFFBOARD":
                self.mode = "OFFBOARD"
                self.auto_land = False
            elif command == "ARM" and self.connected and self.mode == "OFFBOARD":
                if self.arm_requested_at is None:
                    self.arm_requested_at = time.monotonic()
                if self.arm_ack_delay_wall <= 0.0:
                    self.armed = True
            elif command == "DISARM" and self.landed_state == ExtendedState.LANDED_STATE_ON_GROUND:
                self.armed = False
                self.arm_requested_at = None
                self.mode = "MANUAL"
            elif command == "AUTO.LAND":
                self.mode = "AUTO.LAND"
                self.auto_land = True
            elif command == "AUTO.LOITER":
                self.mode = "AUTO.LOITER"

    def _set_mode(self, request):
        with self.lock:
            if request.custom_mode:
                self.mode = request.custom_mode
                self.auto_land = request.custom_mode.upper() == "AUTO.LAND"
        return SetModeResponse(mode_sent=True)

    @staticmethod
    def _yaw_from_pose(pose: Pose) -> float:
        q = pose.orientation
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    @staticmethod
    def _advance(value: float, target: float, maximum_step: float) -> float:
        delta = target - value
        if abs(delta) <= maximum_step:
            return target
        return value + math.copysign(maximum_step, delta)

    def _advance_dynamics(self) -> None:
        if (
            not self.armed
            and self.arm_requested_at is not None
            and time.monotonic() - self.arm_requested_at >= self.arm_ack_delay_wall
        ):
            self.armed = True
        if not self.armed:
            self.z = 0.0
            self.landed_state = ExtendedState.LANDED_STATE_ON_GROUND
            return

        if self.auto_land:
            target_x = 0.0
            target_y = 0.0
            target_z = 0.0
            target_yaw = 0.0
        else:
            target_x = self.target.position.x
            target_y = self.target.position.y
            target_z = max(0.0, self.target.position.z)
            target_yaw = self._yaw_from_pose(self.target)

        position_step = self.linear_speed * self.sim_step
        dx = target_x - self.x
        dy = target_y - self.y
        dz = target_z - self.z
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if distance <= position_step or distance <= 1e-12:
            self.x, self.y, self.z = target_x, target_y, target_z
        else:
            scale = position_step / distance
            self.x += dx * scale
            self.y += dy * scale
            self.z += dz * scale

        yaw_error = math.atan2(math.sin(target_yaw - self.yaw), math.cos(target_yaw - self.yaw))
        self.yaw += max(
            -self.yaw_speed * self.sim_step,
            min(self.yaw_speed * self.sim_step, yaw_error),
        )
        self.yaw = math.atan2(math.sin(self.yaw), math.cos(self.yaw))

        if self.z <= 0.02 and target_z <= 0.02:
            self.z = 0.0
            self.landed_state = ExtendedState.LANDED_STATE_ON_GROUND
        else:
            self.landed_state = ExtendedState.LANDED_STATE_IN_AIR

    def _publish(self) -> None:
        stamp = rospy.Time.from_sec(self.sim_time)
        self.clock_pub.publish(Clock(clock=stamp))

        state = State()
        state.header.stamp = stamp
        state.connected = self.connected
        state.armed = self.armed
        state.mode = self.mode
        self.state_pub.publish(state)

        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "map"
        pose.pose.position.x = self.x
        pose.pose.position.y = self.y
        pose.pose.position.z = self.z
        pose.pose.orientation.z = math.sin(self.yaw * 0.5)
        pose.pose.orientation.w = math.cos(self.yaw * 0.5)
        self.pose_pub.publish(pose)

        velocity = TwistStamped()
        velocity.header.stamp = stamp
        velocity.header.frame_id = "map"
        self.velocity_pub.publish(velocity)

        extended = ExtendedState()
        extended.header.stamp = stamp
        extended.landed_state = self.landed_state
        self.extended_pub.publish(extended)

        camera_info = CameraInfo()
        camera_info.header.stamp = stamp
        camera_info.header.frame_id = "camera_link"
        camera_info.width = 1280
        camera_info.height = 720
        camera_info.K = [369.502083, 0.0, 640.0, 0.0, 369.502083, 360.0, 0.0, 0.0, 1.0]
        self.camera_info_pub.publish(camera_info)

        setpoint = PositionTarget()
        setpoint.header.stamp = stamp
        setpoint.coordinate_frame = PositionTarget.FRAME_LOCAL_NED
        setpoint.position.x = self.target.position.x
        setpoint.position.y = self.target.position.y
        setpoint.position.z = self.target.position.z
        setpoint.yaw = self._yaw_from_pose(self.target)
        self.raw_setpoint_pub.publish(setpoint)
        # Test-only stand-ins for the three independently tested perception
        # processes.  The real pipeline aggregator and mission subscription are
        # still exercised end to end by the rostest.
        perception_ready = True
        if self.arm_requested_at is not None:
            arm_age = time.monotonic() - self.arm_requested_at
            perception_ready = not (
                self.perception_drop_after_arm_wall
                <= arm_age
                < self.perception_drop_after_arm_wall
                + self.perception_drop_duration_wall
            )
        self.runtime_ready_pub.publish(Bool(data=perception_ready))
        self.localizer_ready_pub.publish(Bool(data=perception_ready))
        self.fusion_ready_pub.publish(Bool(data=perception_ready))

    def spin(self) -> None:
        while not rospy.is_shutdown():
            started = time.monotonic()
            with self.lock:
                self.sim_time += self.sim_step
                self._advance_dynamics()
                self._publish()
            remaining = self.wall_step - (time.monotonic() - started)
            if remaining > 0.0:
                time.sleep(remaining)


if __name__ == "__main__":
    try:
        FakeVtolBridge().spin()
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        pass
