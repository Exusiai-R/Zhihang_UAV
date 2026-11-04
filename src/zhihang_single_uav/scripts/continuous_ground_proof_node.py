#!/usr/bin/env python3
"""Prove continuous safe ground state from three live ROS subscriptions."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Any, Dict, Optional

import rospy
from mavros_msgs.msg import ExtendedState, State
from std_msgs.msg import String

from zhihang_single_uav.ground_proof import ContinuousGroundProof


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Require coherent, fresh MAVROS and team-status ground evidence "
            "for one continuous wall-clock interval."
        )
    )
    parser.add_argument("--timeout-sec", type=float, required=True)
    parser.add_argument("--stable-sec", type=float, default=3.0)
    parser.add_argument("--state-max-age-sec", type=float, default=6.0)
    parser.add_argument("--extended-max-age-sec", type=float, default=4.0)
    parser.add_argument("--status-max-age-sec", type=float, default=2.5)
    parser.add_argument("--max-span-sec", type=float, default=6.0)
    parser.add_argument("--minimum-samples", type=int, default=2)
    parser.add_argument("--require-terminal", action="store_true")
    parser.add_argument(
        "--state-topic",
        default="/standard_vtol_0/mavros/state",
    )
    parser.add_argument(
        "--extended-state-topic",
        default="/standard_vtol_0/mavros/extended_state",
    )
    parser.add_argument(
        "--status-topic",
        default="/team/single_uav/status",
    )
    return parser


def _emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def _error_payload(
    *, message: str, elapsed_sec: float = 0.0, details: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "passed": False,
        "outcome": "ERROR",
        "exit_code": 2,
        "elapsed_wall_sec": round(max(0.0, elapsed_sec), 6),
        "clock": "monotonic_receive_time",
        "error": message,
    }
    if details is not None:
        payload["details"] = details
    return payload


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if not math.isfinite(args.timeout_sec) or args.timeout_sec <= 0.0:
        _emit(_error_payload(message="timeout-sec must be positive and finite"))
        return 2

    started = time.monotonic()
    try:
        proof = ContinuousGroundProof(
            require_terminal=args.require_terminal,
            state_max_age_sec=args.state_max_age_sec,
            extended_max_age_sec=args.extended_max_age_sec,
            status_max_age_sec=args.status_max_age_sec,
            max_span_sec=args.max_span_sec,
            stable_sec=args.stable_sec,
            minimum_samples=args.minimum_samples,
        )
        rospy.init_node(
            "zhihang_continuous_ground_proof",
            anonymous=True,
            disable_signals=True,
        )
        subscribers = (
            rospy.Subscriber(
                args.state_topic,
                State,
                lambda message: proof.observe_state(
                    connected=message.connected,
                    armed=message.armed,
                    received_at=time.monotonic(),
                ),
                queue_size=1,
                tcp_nodelay=True,
            ),
            rospy.Subscriber(
                args.extended_state_topic,
                ExtendedState,
                lambda message: proof.observe_extended_state(
                    landed_state=message.landed_state,
                    received_at=time.monotonic(),
                ),
                queue_size=1,
                tcp_nodelay=True,
            ),
            rospy.Subscriber(
                args.status_topic,
                String,
                lambda message: proof.observe_status(
                    data=message.data,
                    received_at=time.monotonic(),
                ),
                queue_size=1,
                tcp_nodelay=True,
            ),
        )
        # Keep strong references until the proof process terminates.
        assert len(subscribers) == 3

        deadline = started + args.timeout_sec
        last = proof.evaluate(time.monotonic())
        while True:
            now = time.monotonic()
            last = proof.evaluate(now)
            if last.passed:
                payload = dict(last.diagnostics)
                payload.update(
                    {
                        "outcome": "PROVEN",
                        "exit_code": 0,
                        "elapsed_wall_sec": round(now - started, 6),
                    }
                )
                _emit(payload)
                return 0
            if now >= deadline or rospy.is_shutdown():
                payload = dict(last.diagnostics)
                payload.update(
                    {
                        "outcome": (
                            "ROS_SHUTDOWN" if rospy.is_shutdown() else "TIMEOUT"
                        ),
                        "exit_code": 2,
                        "elapsed_wall_sec": round(now - started, 6),
                    }
                )
                _emit(payload)
                return 2
            # Do not use rospy.Rate/rospy.sleep: both may follow frozen or
            # accelerated /clock.  Qualification cleanup is wall-clock safety.
            time.sleep(min(0.05, max(0.0, deadline - now)))
    except (KeyboardInterrupt, rospy.ROSInterruptException) as exc:
        _emit(
            _error_payload(
                message="ground proof interrupted: {}".format(exc),
                elapsed_sec=time.monotonic() - started,
            )
        )
        return 2
    except Exception as exc:  # fail closed and leave a machine-readable reason
        _emit(
            _error_payload(
                message="{}: {}".format(type(exc).__name__, exc),
                elapsed_sec=time.monotonic() - started,
            )
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
