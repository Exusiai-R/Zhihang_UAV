#!/usr/bin/env python3
"""Read-only three-UAV fleet monitor and assignment shadow publisher."""

import json
import math
import threading
import time

import rospy
from mavros_msgs.msg import State
from std_msgs.msg import String

from zhihang_fleet_manager.coverage_planner import (
    CoverageParameters,
    RectangleBoundary,
    plan_three_uav_coverage,
)
from zhihang_fleet_manager.fleet_coordinator import (
    FleetCoordinator,
    UavObservation,
)


def _strict_bool(name, default):
    value = rospy.get_param(name, default)
    if type(value) is not bool:
        raise ValueError("{} must be boolean".format(name))
    return value


def _positive(name, default):
    value = float(rospy.get_param(name, default))
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be positive and finite".format(name))
    return value


class FleetShadowNode:
    def __init__(self):
        self.lock = threading.RLock()
        self.status_timeout = _positive("~status_timeout_sec", 2.0)
        self.state_timeout = _positive("~state_timeout_sec", 6.0)
        self.planning_enabled = _strict_bool("~planning_enabled", False)
        self.status_rows = {}
        self.state_rows = {}
        self.parse_errors = {index: "missing status" for index in range(3)}
        self.plan = self._load_plan() if self.planning_enabled else None
        task_ids = (
            tuple(route.task_id for route in self.plan.routes)
            if self.plan is not None
            else tuple("monitor-slot-uav{}".format(index) for index in range(3))
        )
        self.coordinator = FleetCoordinator(
            task_ids,
            status_timeout_sec=self.status_timeout,
            failure_grace_sec=_positive("~failure_grace_sec", 3.0),
            max_reassignments_per_task=rospy.get_param(
                "~max_reassignments_per_task", 2
            ),
        )
        self.status_pub = rospy.Publisher(
            "/team/fleet_shadow/status", String, queue_size=1, latch=True
        )
        self.assignments_pub = rospy.Publisher(
            "/team/fleet_shadow/assignments", String, queue_size=1, latch=True
        )
        self.subscribers = []
        for index in range(3):
            self.subscribers.append(
                rospy.Subscriber(
                    "/team/uav{}/status".format(index),
                    String,
                    self._status_cb,
                    callback_args=index,
                    queue_size=1,
                    tcp_nodelay=True,
                )
            )
            self.subscribers.append(
                rospy.Subscriber(
                    "/standard_vtol_{}/mavros/state".format(index),
                    State,
                    self._state_cb,
                    callback_args=index,
                    queue_size=1,
                    tcp_nodelay=True,
                )
            )
        self.timer = rospy.Timer(
            rospy.Duration.from_sec(1.0 / _positive("~publish_rate_hz", 2.0)),
            self._tick,
        )
        rospy.loginfo(
            "fleet shadow monitor started: planning=%s; no control or score publishers exist",
            self.planning_enabled,
        )

    def _load_plan(self):
        boundary = rospy.get_param("~boundary", None)
        parameters = rospy.get_param("~coverage", None)
        if not isinstance(boundary, dict) or not isinstance(parameters, dict):
            raise ValueError("enabled planning requires boundary and coverage mappings")
        verified = boundary.get("verified", False)
        if type(verified) is not bool or not verified:
            raise ValueError("enabled planning requires boundary.verified=true")
        rectangle = RectangleBoundary(
            x_min=boundary.get("x_min"),
            x_max=boundary.get("x_max"),
            y_min=boundary.get("y_min"),
            y_max=boundary.get("y_max"),
            frame_id=boundary.get("frame_id", "map"),
            verified=verified,
            verification_ref=boundary.get("verification_ref", ""),
        )
        config = CoverageParameters(
            lane_spacing_m=parameters.get("lane_spacing_m"),
            endpoint_margin_m=parameters.get("endpoint_margin_m"),
            cruise_speed_mps=parameters.get("cruise_speed_mps"),
            partition_axis=parameters.get("partition_axis", "x"),
            max_segment_length_m=parameters.get("max_segment_length_m", 50.0),
        )
        return plan_three_uav_coverage(rectangle, config)

    def _status_cb(self, message, index):
        now = time.monotonic()
        with self.lock:
            try:
                payload = json.loads(message.data)
                if not isinstance(payload, dict):
                    raise ValueError("status is not an object")
                state = str(payload.get("state", "INVALID")).strip().upper()
                health = payload.get("health")
                if not isinstance(health, dict):
                    raise ValueError("health object is missing")
                self.status_rows[index] = (payload, state, health, now)
                self.parse_errors[index] = ""
            except (TypeError, ValueError) as exc:
                self.parse_errors[index] = str(exc)

    def _state_cb(self, message, index):
        with self.lock:
            self.state_rows[index] = (message, time.monotonic())

    def _observe(self, index, now):
        status = self.status_rows.get(index)
        mavros = self.state_rows.get(index)
        state = "INVALID"
        connected = False
        armed = False
        healthy = False
        safety_violation = False
        status_age = None
        state_age = None
        if status is not None:
            payload, state, health, received_at = status
            status_age = max(0.0, now - received_at)
            connected = bool(health.get("connected", False))
            healthy = bool(health.get("critical_health", False))
            safety_violation = bool(payload.get("control_authorized", False))
            if status_age > self.status_timeout:
                connected = False
                healthy = False
        if mavros is not None:
            message, received_at = mavros
            state_age = max(0.0, now - received_at)
            if state_age <= self.state_timeout:
                connected = connected and bool(message.connected)
                armed = bool(message.armed)
            else:
                connected = False
        else:
            connected = False
        safety_violation = safety_violation or armed
        healthy = healthy and not safety_violation and not self.parse_errors[index]
        self.coordinator.observe(
            UavObservation(index, now, connected, healthy, armed, state)
        )
        return {
            "uav_index": index,
            "mission_state": state,
            "connected": connected,
            "armed": armed,
            "healthy": healthy,
            "status_age_sec": status_age,
            "status_stale": status_age is None or status_age > self.status_timeout,
            "state_age_sec": state_age,
            "state_stale": state_age is None or state_age > self.state_timeout,
            "parse_error": self.parse_errors[index],
            "shadow_safety_violation": safety_violation,
        }

    @staticmethod
    def _assignment_dict(item):
        return {
            "task_id": item.task_id,
            "original_uav": item.original_uav,
            "assigned_uav": item.assigned_uav,
            "generation": item.generation,
            "reassignment_count": item.reassignment_count,
            "state": item.state,
            "reason": item.reason,
        }

    def _tick(self, _event):
        now = time.monotonic()
        with self.lock:
            vehicles = [self._observe(index, now) for index in range(3)]
            snapshot = self.coordinator.snapshot(now)
            assignments = [
                self._assignment_dict(item) for item in snapshot.assignments
            ]
            planning_blocked = None
            if not self.planning_enabled:
                planning_blocked = (
                    "planning disabled until a verified boundary and audit reference are supplied"
                )
            status = {
                "schema_version": 1,
                "mode": "PLANNED_SHADOW" if self.planning_enabled else "MONITOR_ONLY",
                "planning_blocked_reason": planning_blocked,
                "control_publishers_created": False,
                "score_publishers_created": False,
                "ready_vehicle_count": snapshot.ready_vehicle_count,
                "vehicles": vehicles,
            }
            assignment_payload = {
                "schema_version": 1,
                "actionable": False,
                "planning_enabled": self.planning_enabled,
                "assignments": assignments if self.planning_enabled else [],
                "all_tasks_complete": snapshot.all_tasks_complete,
            }
        self.status_pub.publish(String(data=json.dumps(status, sort_keys=True)))
        self.assignments_pub.publish(
            String(data=json.dumps(assignment_payload, sort_keys=True))
        )


def main():
    rospy.init_node("zhihang_fleet_shadow")
    FleetShadowNode()
    rospy.spin()


if __name__ == "__main__":
    main()
