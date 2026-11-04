#!/usr/bin/env python3
"""Fail-closed perception-pipeline health publisher for one UAV."""

import json
import math
import threading
import time

import rospy
from std_msgs.msg import Bool, String
from zhihang_perception_msgs.msg import PipelineHealth
from zhihang_runtime_common import WallPeriodicTask

from zhihang_single_uav.pipeline_health import PipelineHealthAggregator


def _positive_param(name: str, default: float) -> float:
    value = rospy.get_param(name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError("{} must be positive and finite".format(name))
    return float(value)


def _strict_bool_param(name: str, default: bool) -> bool:
    value = rospy.get_param(name, default)
    if type(value) is not bool:
        raise ValueError("{} must be boolean".format(name))
    return value


def _namespace(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("team_ns must be a non-empty string")
    result = "/" + value.strip().strip("/")
    if result == "/":
        raise ValueError("team_ns cannot be the global namespace")
    return result


def _topic_param(name: str, default: str) -> str:
    value = rospy.get_param(name, default)
    if not isinstance(value, str) or not value.startswith("/") or value.endswith("/"):
        raise ValueError("{} must be an absolute ROS topic".format(name))
    return value


class PipelineHealthNode:
    def __init__(self) -> None:
        raw_uav_id = rospy.get_param("~uav_id", 0)
        if isinstance(raw_uav_id, bool) or not isinstance(raw_uav_id, int):
            raise ValueError("uav_id must be a non-negative integer")
        if raw_uav_id < 0:
            raise ValueError("uav_id must be a non-negative integer")
        self.uav_id = raw_uav_id
        self.uav_name = "uav{}".format(self.uav_id)
        self.team_ns = _namespace(rospy.get_param("~team_ns", "/team"))

        freshness = _positive_param("~freshness_timeout_sec", 2.5)
        stable = _positive_param("~preflight_stable_sec", 2.0)
        grace = _positive_param("~flight_grace_sec", 1.5)
        mission_timeout = _positive_param("~mission_timeout_sec", 1.0)
        publish_rate = _positive_param("~publish_rate_hz", 5.0)
        in_flight_states = rospy.get_param("~in_flight_states", None)
        if in_flight_states is not None and not isinstance(in_flight_states, list):
            raise ValueError("in_flight_states must be a YAML list")

        kwargs = {}
        if in_flight_states is not None:
            kwargs["in_flight_states"] = tuple(str(item).upper() for item in in_flight_states)
        self.aggregator = PipelineHealthAggregator(
            freshness_timeout_sec=freshness,
            preflight_stable_sec=stable,
            flight_grace_sec=grace,
            mission_timeout_sec=mission_timeout,
            **kwargs
        )
        self.lock = threading.RLock()
        self.shutdown_started = False

        base = "{}/perception/{}".format(self.team_ns, self.uav_name)
        runtime_ready_topic = _topic_param(
            "~runtime_ready_topic", base + "/ready"
        )
        localizer_ready_topic = _topic_param(
            "~localizer_ready_topic",
            "{}/localization/{}/ready".format(self.team_ns, self.uav_name),
        )
        fusion_ready_topic = _topic_param(
            "~fusion_ready_topic", self.team_ns + "/fusion/ready"
        )
        mission_state_topic = _topic_param(
            "~mission_state_topic", self.team_ns + "/single_uav/mission_state"
        )
        health_topic = _topic_param("~health_topic", base + "/pipeline_health")
        aggregate_ready_topic = _topic_param(
            "~aggregate_ready_topic", base + "/pipeline_ready"
        )

        self.health_pub = rospy.Publisher(
            health_topic, PipelineHealth, queue_size=1, latch=True
        )
        self.ready_pub = rospy.Publisher(
            aggregate_ready_topic, Bool, queue_size=1, latch=True
        )
        self.ready_pub.publish(Bool(data=False))

        self.subscribers = [
            rospy.Subscriber(
                runtime_ready_topic,
                Bool,
                self._dependency_callback,
                callback_args="runtime",
                queue_size=1,
                tcp_nodelay=True,
            ),
            rospy.Subscriber(
                localizer_ready_topic,
                Bool,
                self._dependency_callback,
                callback_args="localizer",
                queue_size=1,
                tcp_nodelay=True,
            ),
            rospy.Subscriber(
                fusion_ready_topic,
                Bool,
                self._dependency_callback,
                callback_args="fusion",
                queue_size=1,
                tcp_nodelay=True,
            ),
            rospy.Subscriber(
                mission_state_topic,
                String,
                self._mission_callback,
                queue_size=1,
                tcp_nodelay=True,
            ),
        ]

        if _strict_bool_param("~subscribe_status_topics", True):
            status_topics = {
                "runtime": _topic_param("~runtime_status_topic", base + "/status"),
                "localizer": _topic_param(
                    "~localizer_status_topic",
                    "{}/localization/{}/status".format(self.team_ns, self.uav_name),
                ),
                "fusion": _topic_param(
                    "~fusion_status_topic", self.team_ns + "/fusion/status"
                ),
            }
            for dependency, topic in status_topics.items():
                self.subscribers.append(
                    rospy.Subscriber(
                        topic,
                        String,
                        self._status_callback,
                        callback_args=dependency,
                        queue_size=1,
                        tcp_nodelay=True,
                    )
                )

        self.status_task = WallPeriodicTask(
            1.0 / publish_rate,
            lambda: self._publish_timer(None),
            name="zhihang_pipeline_health_{}".format(self.uav_name),
            on_error=self._wall_task_error,
        )
        self.status_task.start()
        rospy.on_shutdown(self.shutdown)
        rospy.loginfo(
            "pipeline health fail-closed: %s runtime=%s localizer=%s fusion=%s mission=%s",
            self.uav_name,
            runtime_ready_topic,
            localizer_ready_topic,
            fusion_ready_topic,
            mission_state_topic,
        )

    def _dependency_callback(self, message: Bool, dependency: str) -> None:
        with self.lock:
            if not self.shutdown_started:
                self.aggregator.observe_dependency(
                    dependency, bool(message.data), time.monotonic()
                )
                self._publish_locked()

    def _mission_callback(self, message: String) -> None:
        with self.lock:
            if not self.shutdown_started:
                self.aggregator.observe_mission(message.data, time.monotonic())

    def _status_callback(self, message: String, dependency: str) -> None:
        with self.lock:
            if not self.shutdown_started:
                self.aggregator.observe_status(
                    dependency, message.data, time.monotonic()
                )

    def _to_message(self, report) -> PipelineHealth:
        message = PipelineHealth()
        message.header.stamp = rospy.Time.now()
        message.uav_id = self.uav_name
        message.state = {
            "READY": PipelineHealth.STATE_READY,
            "DEGRADED": PipelineHealth.STATE_DEGRADED,
            "LOST": PipelineHealth.STATE_LOST,
        }[report.state]
        dependencies = {item.name: item for item in report.gate.dependencies}
        message.runtime_ready = bool(
            dependencies["runtime"].ready and dependencies["runtime"].fresh
        )
        message.localization_ready = bool(
            dependencies["localizer"].ready and dependencies["localizer"].fresh
        )
        message.fusion_ready = bool(
            dependencies["fusion"].ready and dependencies["fusion"].fresh
        )
        message.detector_output_age_sec = report.detector_output_age_sec
        message.localization_batch_age_sec = report.localization_batch_age_sec
        message.pose_gap_ms = report.pose_gap_ms
        message.reason = report.reason_json
        return message

    def _publish_timer(self, _event) -> None:
        with self.lock:
            if self.shutdown_started:
                return
            self._publish_locked()

    def _publish_locked(self) -> None:
        """Publish from the timer or a real dependency heartbeat.

        The timer is retained to discover complete silence, while dependency
        callbacks provide wall-clock-paced output when simulation time is
        slower than real time.
        """

        report = self.aggregator.snapshot(time.monotonic())
        message = self._to_message(report)
        self.health_pub.publish(message)
        self.ready_pub.publish(Bool(data=report.healthy))

    def _lost_message(self, reason: str) -> PipelineHealth:
        message = PipelineHealth()
        message.header.stamp = rospy.Time.now()
        message.uav_id = self.uav_name
        message.state = PipelineHealth.STATE_LOST
        message.detector_output_age_sec = -1.0
        message.localization_batch_age_sec = -1.0
        message.pose_gap_ms = -1.0
        message.reason = json.dumps(
            {
                "aggregate": str(reason),
                "dependencies": {
                    "fusion": "lost",
                    "localizer": "lost",
                    "runtime": "lost",
                },
                "state": "LOST",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return message

    def _wall_task_error(self, error: BaseException) -> None:
        rospy.logfatal("pipeline wall-clock status task stopped: %s", error)
        with self.lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            message = self._lost_message(
                "wall-clock pipeline task stopped: {}".format(error)
            )
        self.health_pub.publish(message)
        self.ready_pub.publish(Bool(data=False))

    def shutdown(self) -> None:
        with self.lock:
            if self.shutdown_started:
                return
            self.shutdown_started = True
            task = getattr(self, "status_task", None)
            message = self._lost_message("node shutdown")
            self.health_pub.publish(message)
            self.ready_pub.publish(Bool(data=False))
        if task is not None:
            task.request_stop()
            if not task.close(2.0):
                rospy.logerr("pipeline wall-clock status task did not stop")
        self.health_pub.publish(message)
        self.ready_pub.publish(Bool(data=False))


def main() -> None:
    rospy.init_node("zhihang_pipeline_health")
    try:
        PipelineHealthNode()
    except Exception as exc:
        rospy.logfatal("pipeline health initialization failed: %s", exc)
        raise
    rospy.spin()


if __name__ == "__main__":
    main()
