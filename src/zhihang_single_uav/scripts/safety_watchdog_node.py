#!/usr/bin/env python3
"""Independent fail-closed watchdog for the single-UAV mission process."""

import json
import math
import subprocess
import threading
import time
from typing import Optional

import rospy
from mavros_msgs.msg import State
from std_msgs.msg import Bool, String

from zhihang_single_uav.watchdog_core import SafetyWatchdog


def strict_bool_param(name: str, default: bool) -> bool:
    value = rospy.get_param(name, default)
    if type(value) is not bool:
        raise ValueError(f"{name} must be an XML-RPC boolean, not {type(value).__name__}")
    return value


class SafetyWatchdogNode:
    WATCHDOG_TOKENS = {
        0: "GUARD_STANDARD_VTOL_0",
        1: "GUARD_STANDARD_VTOL_1",
        2: "GUARD_STANDARD_VTOL_2",
    }

    def __init__(self) -> None:
        rospy.init_node("zhihang_single_uav_safety_watchdog")
        self.lock = threading.RLock()
        self.uav_id = int(rospy.get_param("~uav_id", 0))
        self.vehicle_ns = str(rospy.get_param(
            "~vehicle_ns", f"/standard_vtol_{self.uav_id}"))
        self.team_ns = str(rospy.get_param("~team_ns", "/team/single_uav")).rstrip("/")
        if not self.team_ns.startswith("/") or not self.team_ns:
            raise ValueError("team_ns must be a non-empty absolute ROS namespace")
        enabled = strict_bool_param("~enable_watchdog", False)
        token = str(rospy.get_param("~watchdog_authorization", ""))
        self.use_sim_time = strict_bool_param("/use_sim_time", False)
        expected_token = self.WATCHDOG_TOKENS.get(self.uav_id)
        self.authorized = (
            enabled
            and expected_token is not None
            and token == expected_token
            and self.vehicle_ns == f"/standard_vtol_{self.uav_id}"
            and self.use_sim_time
        )
        if (enabled or bool(token)) and not self.authorized:
            rospy.logerr("Watchdog authorization failed; MAVROS mode calls remain disabled")
        self.trip_log_error = strict_bool_param("~trip_log_error", True)

        heartbeat_timeout = float(rospy.get_param("~heartbeat_timeout_sec", 1.0))
        land_delay = float(rospy.get_param("~land_delay_sec", 5.0))
        retry_interval = float(rospy.get_param("~retry_interval_sec", 1.0))
        self.state_timeout = float(rospy.get_param("~state_timeout_sec", 2.5))
        if not math.isfinite(self.state_timeout) or self.state_timeout <= 0.0:
            raise ValueError("state_timeout_sec must be positive and finite")
        self.mode_call_timeout = float(
            rospy.get_param("~mode_call_timeout_sec", 2.0)
        )
        if (
            not math.isfinite(self.mode_call_timeout)
            or self.mode_call_timeout <= 0.0
            or self.mode_call_timeout > 5.0
        ):
            raise ValueError("mode_call_timeout_sec must be in (0, 5]")
        self.controller = SafetyWatchdog(heartbeat_timeout, land_delay, retry_interval)
        self.state_msg: Optional[State] = None
        self.last_state_mono: Optional[float] = None
        self.mode_calls_in_flight = set()
        self.trip_logged = False
        self.last_status_at = float("-inf")

        self.ready_pub = rospy.Publisher(
            self.team_ns + "/watchdog/ready", Bool, queue_size=1
        )
        self.tripped_pub = rospy.Publisher(
            self.team_ns + "/watchdog/tripped", Bool, queue_size=1, latch=True
        )
        self.status_pub = rospy.Publisher(
            self.team_ns + "/watchdog/status", String, queue_size=1, latch=True
        )
        self.tripped_pub.publish(Bool(data=False))

        rospy.Subscriber(
            self.team_ns + "/mission_state", String, self._heartbeat_cb, queue_size=1
        )
        rospy.Subscriber(
            self.vehicle_ns + "/mavros/state", State, self._state_cb, queue_size=1
        )

    def _heartbeat_cb(self, msg: String) -> None:
        with self.lock:
            self.controller.observe_heartbeat(time.monotonic(), msg.data)

    def _state_cb(self, msg: State) -> None:
        with self.lock:
            self.state_msg = msg
            self.last_state_mono = time.monotonic()

    def _request_mode_async(self, mode: str) -> None:
        if mode not in ("AUTO.LOITER", "AUTO.LAND"):
            rospy.logerr("Watchdog refused an unsupported mode request: %s", mode)
            return
        with self.lock:
            if mode in self.mode_calls_in_flight:
                return
            self.mode_calls_in_flight.add(mode)

        def worker() -> None:
            try:
                service = self.vehicle_ns + "/mavros/set_mode"
                result = subprocess.run(
                    (
                        "rosservice",
                        "call",
                        service,
                        "{base_mode: 0, custom_mode: '%s'}" % mode,
                    ),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    timeout=self.mode_call_timeout,
                    check=False,
                    start_new_session=True,
                )
                if result.returncode != 0 or "mode_sent: True" not in result.stdout:
                    rospy.logerr(
                        "Watchdog MAVROS mode request was rejected for %s: %s",
                        mode,
                        result.stdout.strip(),
                    )
            except subprocess.TimeoutExpired:
                rospy.logerr(
                    "Watchdog MAVROS mode request timed out after %.3fs for %s",
                    self.mode_call_timeout,
                    mode,
                )
            except Exception as exc:
                rospy.logerr("Watchdog MAVROS mode request failed for %s: %s", mode, exc)
            finally:
                with self.lock:
                    self.mode_calls_in_flight.discard(mode)

        threading.Thread(target=worker, name="watchdog-set-mode", daemon=True).start()

    def spin(self) -> None:
        while not rospy.is_shutdown():
            now = time.monotonic()
            with self.lock:
                state_fresh = (
                    self.last_state_mono is not None
                    and now - self.last_state_mono <= self.state_timeout
                )
                armed = (
                    bool(self.state_msg.armed)
                    if self.state_msg is not None and state_fresh
                    else None
                )
                mode = self.state_msg.mode if self.state_msg is not None and state_fresh else ""
                telemetry_healthy = (
                    state_fresh
                    and self.state_msg is not None
                    and bool(self.state_msg.connected)
                )
                output = self.controller.update(
                    now, armed, mode, telemetry_healthy=telemetry_healthy
                )
                ready = self.authorized and telemetry_healthy and not output.tripped
                self.ready_pub.publish(Bool(data=ready))
                if output.tripped:
                    self.tripped_pub.publish(Bool(data=True))
                    if not self.trip_logged:
                        self.trip_logged = True
                        if self.trip_log_error:
                            rospy.logerr("Safety watchdog tripped: %s", output.reason)
                        else:
                            rospy.loginfo("Safety watchdog tripped in test mode: %s", output.reason)
                if now - self.last_status_at >= 0.5:
                    self.last_status_at = now
                    self.status_pub.publish(
                        String(
                            data=json.dumps(
                                {
                                    "authorized": self.authorized,
                                    "ready": ready,
                                    "tripped": output.tripped,
                                    "phase": output.phase.value,
                                    "reason": output.reason,
                                    "armed": armed,
                                    "mode": mode,
                                    "state_fresh": state_fresh,
                                    "telemetry_healthy": telemetry_healthy,
                                },
                                sort_keys=True,
                            )
                        )
                    )
                action = output.action if self.authorized else None
            if action is not None:
                self._request_mode_async(action)
            time.sleep(0.05)


if __name__ == "__main__":
    try:
        SafetyWatchdogNode().spin()
    except (rospy.ROSInterruptException, KeyboardInterrupt):
        pass
