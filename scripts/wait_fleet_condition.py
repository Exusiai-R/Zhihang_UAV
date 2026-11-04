#!/usr/bin/env python3
"""Wall-clock bounded readiness/terminal check for the formal launcher."""

import argparse
import json
import threading
import time

import rospy
from std_msgs.msg import String
from zhihang_fleet_msgs.msg import FleetProgress


class Monitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.progress = None
        self.progress_at = 0.0
        self.missions = {}
        self.mission_at = {}
        rospy.Subscriber("/team/fleet/progress", FleetProgress, self._progress)
        for index in range(3):
            rospy.Subscriber(
                "/team/uav{}/status".format(index), String,
                self._mission, callback_args=index)

    def _progress(self, message):
        with self.lock:
            self.progress = message
            self.progress_at = time.monotonic()

    def _mission(self, message, index):
        try:
            payload = json.loads(message.data)
        except (TypeError, ValueError):
            return
        with self.lock:
            self.missions[index] = payload
            self.mission_at[index] = time.monotonic()

    def ready(self):
        now = time.monotonic()
        with self.lock:
            progress = self.progress
            if progress is None or now - self.progress_at > 2.0:
                return False
            if not progress.authorized or progress.phase != "WAITING_READY":
                return False
            if len(progress.vehicles) != 3:
                return False
            for row in progress.vehicles:
                if not (row.connected and row.healthy and not row.armed and row.landed
                        and row.transform_ready and row.perception_ready
                        and not row.failure_reason):
                    return False
            if set(self.missions) != {0, 1, 2}:
                return False
            for index, payload in self.missions.items():
                if now - self.mission_at[index] > 2.0:
                    return False
                if (payload.get("state") != "WAIT_READY"
                        or payload.get("preflight_ready") is not True
                        or float(payload.get("preflight_stable_sec", 0.0)) < 4.0
                        or payload.get("arm_transaction_pending") is not False):
                    return False
            return True

    def complete(self):
        now = time.monotonic()
        with self.lock:
            progress = self.progress
            return bool(
                progress is not None
                and now - self.progress_at <= 3.0
                and progress.phase == "COMPLETE"
                and not progress.failure_latched
                and len(progress.vehicles) == 3
                and all(not row.armed and row.landed for row in progress.vehicles)
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("condition", choices=("ready", "complete"))
    parser.add_argument("--timeout", type=float, required=True)
    args = parser.parse_args()
    rospy.init_node("formal_fleet_condition", anonymous=True)
    monitor = Monitor()
    deadline = time.monotonic() + args.timeout
    check = monitor.ready if args.condition == "ready" else monitor.complete
    while time.monotonic() < deadline and not rospy.is_shutdown():
        if check():
            return 0
        time.sleep(0.2)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
