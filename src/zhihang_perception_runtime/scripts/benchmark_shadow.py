#!/usr/bin/env python3
"""Record and evaluate a wall-clock perception shadow stability run."""

import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import rospy
from std_msgs.msg import String

from zhihang_perception_runtime.benchmark_metrics import (
    DEFAULT_THRESHOLDS,
    evaluate,
    summarize,
)


class StatusCollector:
    def __init__(self, topic: str) -> None:
        self._condition = threading.Condition()
        self.samples = []
        self.parse_errors = 0
        self.subscriber = rospy.Subscriber(
            topic, String, self._callback, queue_size=20, tcp_nodelay=True)

    def _callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except (TypeError, ValueError):
            with self._condition:
                self.parse_errors += 1
            return
        payload["received_monotonic_sec"] = time.monotonic()
        with self._condition:
            self.samples.append(payload)
            self._condition.notify_all()

    def wait_for_first(self, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        with self._condition:
            while not self.samples and not rospy.is_shutdown():
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError("timed out waiting for perception status")
                self._condition.wait(min(0.2, remaining))


def _atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".{}.{}.tmp".format(path.name, os.getpid()))
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--topic", default="/team/perception/uav0/status")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(rospy.myargv()[1:])
    if args.duration <= 0.0:
        parser.error("--duration must be positive")

    rospy.init_node("zhihang_perception_shadow_benchmark", anonymous=True)
    collector = StatusCollector(args.topic)
    collector.wait_for_first(15.0)
    started = time.monotonic()
    deadline = started + args.duration
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    finished = time.monotonic()
    with collector._condition:
        samples = tuple(collector.samples)
        parse_errors = collector.parse_errors
    summary = summarize(samples, finished - started)
    passed, failures = evaluate(summary)
    if parse_errors:
        passed = False
        failures = failures + ("status JSON parse errors occurred",)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "topic": args.topic,
        "thresholds": DEFAULT_THRESHOLDS,
        "summary": summary,
        "status_parse_errors": parse_errors,
        "passed": passed,
        "failures": list(failures),
    }
    output = Path(args.output).expanduser().resolve()
    _atomic_json(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    print("report={}".format(output))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
