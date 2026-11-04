#!/usr/bin/env python3
"""Authorized ROS adapter for the fail-closed P2 fleet dispatch core."""

import math
import threading
import time

import rospy
from std_srvs.srv import Trigger, TriggerResponse
from zhihang_fleet_msgs.msg import (
    CoverageSegment,
    FleetProgress,
    FleetUavStatus,
    RoutePoint,
)
from zhihang_fleet_msgs.srv import (
    CommitPlan,
    CommitPlanRequest,
    Directive,
    DirectiveRequest,
    Release,
    ReleaseRequest,
    StagePlan,
    StagePlanRequest,
)
from zhihang_runtime_common import WallPeriodicTask

from zhihang_fleet_manager.fleet_control_core import (
    AUTHORIZATION_TOKEN,
    DispatchAction,
    FleetDispatchCore,
    UavControlStatus,
    build_p2_full_coverage_plan,
    route_length_by_uav,
    validate_release_start_timeouts,
)


_DIRECTIVE_VALUES = {
    "HOLD": DirectiveRequest.HOLD,
    "RESUME": DirectiveRequest.RESUME,
    "RETURN": DirectiveRequest.RETURN,
    "CANCEL_GROUNDED": DirectiveRequest.CANCEL_GROUNDED,
    "LAND_CLEARANCE": DirectiveRequest.LAND_CLEARANCE,
}

_RELEASE_SERVICE_TIMEOUT_DEFAULT_SEC = 8.0
_RELEASE_SERVICE_TIMEOUT_HARD_MAX_SEC = 10.0
_START_TRANSACTION_TIMEOUT_DEFAULT_SEC = 115.0
_START_TRANSACTION_TIMEOUT_HARD_MAX_SEC = 120.0
_INTERRUPT_POLL_SEC = 0.05


class _StartInterrupted(RuntimeError):
    """Raised when a fleet-start transaction must stop before another effect."""


class _StartTransaction:
    def __init__(self, deadline, cancel_generation):
        self.deadline = float(deadline)
        self.cancel_generation = int(cancel_generation)
        self.cancel_event = threading.Event()
        self.cancel_reason = ""


def _positive(name, default):
    configured = rospy.get_param(name, default)
    if isinstance(configured, bool):
        raise ValueError("{} must be numeric, not boolean".format(name))
    value = float(configured)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("{} must be positive and finite".format(name))
    return value


def _bounded_positive(name, default, maximum):
    value = _positive(name, default)
    if value > maximum:
        raise ValueError(
            "{} must not exceed the hard safety cap {:.3f}s".format(name, maximum)
        )
    return value


def _absolute_template(name, default):
    value = str(rospy.get_param(name, default)).strip()
    if not value.startswith("/") or "{uav}" not in value:
        raise ValueError(
            "{} must be an absolute topic/service template containing {{uav}}".format(
                name
            )
        )
    for index in range(3):
        rendered = value.format(uav=index)
        if not rendered.startswith("/"):
            raise ValueError("{} rendered a non-absolute name".format(name))
    return value


class FleetControlNode:
    def __init__(self):
        # Status callbacks only take ``lock`` briefly.  Potentially blocking
        # team-service transactions are serialized by ``operation_lock`` and
        # never prevent fresh status reception.
        self.lock = threading.RLock()
        self.operation_lock = threading.Lock()
        self.rpc_lock = threading.Lock()
        self.rpc_calls = {}
        self.shutdown_event = threading.Event()
        self.start_state_lock = threading.Lock()
        self.start_cancel_generation = 0
        self.active_start_transaction = None
        # One-way for the lifetime of this coordinator. Once an operator or a
        # local fatal path requests RETURN, no in-flight or future RELEASE may
        # cross its invocation/response boundary.
        self.release_cancel_event = threading.Event()
        self.release_cancel_reason = ""
        self.mission_sim_start_sec = None
        self.plan = build_p2_full_coverage_plan()
        authorization = str(rospy.get_param("~fleet_authorization", ""))
        mission_time_limit_sec = _positive("~mission_time_limit_sec", 35.0 * 60.0)
        landing_reserve_sec = _positive("~landing_reserve_sec", 5.0 * 60.0)
        if landing_reserve_sec >= mission_time_limit_sec:
            raise ValueError(
                "landing_reserve_sec must be below mission_time_limit_sec"
            )
        self.core = FleetDispatchCore(
            self.plan,
            authorization_token=authorization,
            status_timeout_sec=_positive("~status_timeout_sec", 2.5),
            prearm_perception_hold_sec=_positive(
                "~prearm_perception_hold_sec", 30.0
            ),
            sequential_release_prearm_hold_sec=_positive(
                "~sequential_release_prearm_hold_sec", 60.0
            ),
            preflight_stable_duration_sec=_positive(
                "~preflight_stable_duration_sec", 4.0
            ),
            mission_time_limit_sec=mission_time_limit_sec,
            landing_reserve_sec=landing_reserve_sec,
        )
        self.mission_time_limit_sec = mission_time_limit_sec
        self.landing_reserve_sec = landing_reserve_sec
        self.search_time_limit_sec = mission_time_limit_sec - landing_reserve_sec
        self.planned_cruise_speed_mps = _positive(
            "~planned_cruise_speed_mps", 9.0)
        self.optional_task_margin_sec = _positive(
            "~optional_task_margin_sec", 60.0)
        self.route_length_by_uav = route_length_by_uav(self.plan)
        self.service_timeout_sec = _positive("~service_timeout_sec", 2.0)
        self.release_service_timeout_sec = _bounded_positive(
            "~release_service_timeout_sec",
            _RELEASE_SERVICE_TIMEOUT_DEFAULT_SEC,
            _RELEASE_SERVICE_TIMEOUT_HARD_MAX_SEC,
        )
        self.start_transaction_timeout_sec = _bounded_positive(
            "~start_transaction_timeout_sec",
            _START_TRANSACTION_TIMEOUT_DEFAULT_SEC,
            _START_TRANSACTION_TIMEOUT_HARD_MAX_SEC,
        )
        validate_release_start_timeouts(
            self.release_service_timeout_sec,
            self.start_transaction_timeout_sec,
        )
        self.status_template = _absolute_template(
            "~status_topic_template", "/team/uav{uav}/fleet/status"
        )
        self.stage_template = _absolute_template(
            "~stage_service_template", "/team/uav{uav}/fleet/stage_plan"
        )
        self.commit_template = _absolute_template(
            "~commit_service_template", "/team/uav{uav}/fleet/commit_plan"
        )
        self.release_template = _absolute_template(
            "~release_service_template", "/team/uav{uav}/fleet/release"
        )
        self.directive_template = _absolute_template(
            "~directive_service_template", "/team/uav{uav}/fleet/directive"
        )

        self.progress_pub = rospy.Publisher(
            "/team/fleet/progress", FleetProgress, queue_size=1, latch=True
        )
        self.subscribers = [
            rospy.Subscriber(
                self.status_template.format(uav=index),
                FleetUavStatus,
                self._status_cb,
                callback_args=index,
                queue_size=1,
                tcp_nodelay=True,
            )
            for index in range(3)
        ]
        self.start_service = rospy.Service(
            "/team/fleet/start", Trigger, self._start_cb
        )
        self.return_service = rospy.Service(
            "/team/fleet/return_home", Trigger, self._return_cb
        )
        self.tick_task = WallPeriodicTask(
            1.0 / _positive("~publish_rate_hz", 2.0),
            lambda: self._tick(None),
            name="zhihang_fleet_control_tick",
            on_error=self._wall_task_error,
        )
        rospy.on_shutdown(self.shutdown)
        self.tick_task.start()
        self._publish_progress()
        if self.core.authorized:
            rospy.logwarn(
                "fleet dispatch is AUTHORIZED for plan %s (%s)",
                self.plan.plan_id,
                self.plan.plan_hash,
            )
        else:
            rospy.logwarn(
                "fleet dispatch is disabled; no team service calls can be made without token %s",
                AUTHORIZATION_TOKEN,
            )

    def _status_cb(self, message, expected_index):
        if int(message.uav_index) != expected_index:
            rospy.logerr_throttle(
                2.0,
                "fleet status identity mismatch on uav%d topic: message says uav%d",
                expected_index,
                int(message.uav_index),
            )
            return
        try:
            status = UavControlStatus(
                uav_index=expected_index,
                received_at=time.monotonic(),
                plan_id=message.plan_id,
                plan_hash=message.plan_hash,
                lane_id=int(message.lane_id),
                segment_id=int(message.segment_id),
                generation=int(message.generation),
                mission_state=message.mission_state,
                progress_ratio=float(message.progress_ratio),
                connected=bool(message.connected),
                healthy=bool(message.healthy),
                armed=bool(message.armed),
                landed=bool(message.landed),
                origin_clear=bool(message.origin_clear),
                transform_ready=bool(message.transform_ready),
                perception_ready=bool(message.perception_ready),
                preflight_ready=bool(message.preflight_ready),
                preflight_stable_sec=float(message.preflight_stable_sec),
                position_x=float(message.position_map.x),
                position_y=float(message.position_map.y),
                position_z=float(message.position_map.z),
                failure_reason=message.failure_reason,
            )
            with self.lock:
                self.core.observe(status)
        except (TypeError, ValueError) as exc:
            rospy.logerr_throttle(
                2.0, "invalid fleet status from uav%d: %s", expected_index, exc
            )

    def _segment_message(self, segment):
        message = CoverageSegment()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = segment.frame_id
        message.plan_id = segment.plan_id
        message.plan_hash = segment.plan_hash
        message.uav_index = segment.uav_index
        message.lane_id = segment.lane_id
        message.segment_id = segment.segment_id
        message.generation = segment.generation
        message.transit_altitude_m = segment.transit_altitude_m
        message.estimated_length_m = segment.estimated_length_m
        message.points = [
            RoutePoint(x=point.x, y=point.y, z=point.z, yaw=point.yaw)
            for point in segment.points
        ]
        return message

    def _new_start_transaction(self):
        with self.start_state_lock:
            generation = self.start_cancel_generation
        return _StartTransaction(
            time.monotonic() + self.start_transaction_timeout_sec,
            generation,
        )

    def _request_start_cancel(self, reason):
        """Cancel the current start without waiting for ``operation_lock``."""

        with self.start_state_lock:
            self.start_cancel_generation += 1
            transaction = self.active_start_transaction
            if transaction is not None:
                transaction.cancel_reason = str(reason)
                transaction.cancel_event.set()
            return transaction is not None

    def _request_release_cancel(self, reason):
        """Irreversibly cancel RELEASE without waiting for ``operation_lock``."""

        with self.start_state_lock:
            newly_latched = not self.release_cancel_event.is_set()
            if newly_latched:
                self.release_cancel_reason = str(reason)
                self.release_cancel_event.set()
            return newly_latched

    def _release_cancel_reason_locked(self):
        if not self.release_cancel_event.is_set():
            return ""
        return self.release_cancel_reason or "fleet release cancellation was latched"

    def _check_release_cancellation(self, boundary, outcome_unknown=False):
        with self.start_state_lock:
            reason = self._release_cancel_reason_locked()
        if reason:
            suffix = (
                "; RELEASE transaction outcome is unknown"
                if outcome_unknown
                else "; RELEASE was not invoked"
            )
            raise RuntimeError("{} at {}{}".format(reason, boundary, suffix))

    def _activate_start_transaction(self, transaction):
        with self.start_state_lock:
            if self.active_start_transaction is not None:
                raise _StartInterrupted("another fleet start transaction is active")
            self.active_start_transaction = transaction
            if self.start_cancel_generation != transaction.cancel_generation:
                transaction.cancel_reason = (
                    "fleet start was superseded by a return/cancel request"
                )
                transaction.cancel_event.set()

    def _deactivate_start_transaction(self, transaction):
        with self.start_state_lock:
            if self.active_start_transaction is transaction:
                self.active_start_transaction = None

    def _start_interrupt_reason_locked(self, transaction, now):
        if self.shutdown_event.is_set() or rospy.is_shutdown():
            return "fleet start cancelled because the coordinator is shutting down"
        if now >= transaction.deadline:
            return "fleet start exceeded its {:.3f}s monotonic transaction deadline".format(
                self.start_transaction_timeout_sec
            )
        if (
            transaction.cancel_event.is_set()
            or self.start_cancel_generation != transaction.cancel_generation
        ):
            return transaction.cancel_reason or (
                "fleet start was cancelled by a concurrent safety request"
            )
        return ""

    def _start_interrupt_reason(self, transaction, now=None):
        timestamp = time.monotonic() if now is None else float(now)
        with self.start_state_lock:
            return self._start_interrupt_reason_locked(transaction, timestamp)

    def _check_start_transaction(self, transaction, boundary):
        reason = self._start_interrupt_reason(transaction)
        if reason:
            raise _StartInterrupted("{} at {}".format(reason, boundary))

    def _acquire_start_operation(self, transaction):
        while True:
            self._check_start_transaction(transaction, "operation-lock wait")
            remaining = transaction.deadline - time.monotonic()
            if remaining <= 0.0:
                continue
            if self.operation_lock.acquire(timeout=min(_INTERRUPT_POLL_SEC, remaining)):
                return

    def _wait_and_call(
        self,
        service_name,
        service_type,
        request,
        start_transaction=None,
        timeout_sec=None,
        release_cancellable=False,
    ):
        if not self.core.authorized:
            raise RuntimeError("authorization invariant blocked a team service call")
        requested_timeout_sec = (
            self.service_timeout_sec if timeout_sec is None else float(timeout_sec)
        )
        if not math.isfinite(requested_timeout_sec) or requested_timeout_sec <= 0.0:
            raise ValueError("service call timeout must be positive and finite")
        started_at = time.monotonic()
        deadline = started_at + requested_timeout_sec
        if start_transaction is not None:
            deadline = min(deadline, start_transaction.deadline)
        effective_timeout_sec = max(0.0, deadline - started_at)

        # Poll service registration so an operator return, shutdown, or the
        # single start deadline can interrupt this wait promptly.
        while True:
            if start_transaction is not None:
                self._check_start_transaction(
                    start_transaction, "{} service-registration wait".format(service_name)
                )
            if release_cancellable:
                self._check_release_cancellation(
                    "{} service-registration wait".format(service_name)
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError(
                    "service {} exhausted its {:.3f}s wall-time bound before "
                    "invocation".format(
                        service_name, effective_timeout_sec
                    )
                )
            try:
                rospy.wait_for_service(
                    service_name, timeout=min(_INTERRUPT_POLL_SEC, remaining)
                )
                break
            except rospy.ROSException:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "service {} was unavailable for {:.3f}s".format(
                            service_name, effective_timeout_sec
                        )
                    )

        # rospy's persistent and non-persistent ServiceProxy calls have no
        # response timeout.  Isolate the call in one daemon worker per service
        # name and wait on a monotonic Event.  A timed-out worker is never
        # duplicated; subsequent attempts fail closed until it actually exits.
        done = threading.Event()
        result = {}

        def invoke():
            try:
                # Deliberately instantiate proxies only inside the authorized
                # call path.
                result["response"] = rospy.ServiceProxy(
                    service_name, service_type
                )(request)
            except BaseException as exc:
                result["error"] = exc
            finally:
                done.set()

        worker = threading.Thread(
            target=invoke,
            name="fleet_rpc_{}".format(service_name.strip("/").replace("/", "_")),
            daemon=True,
        )
        entry = (done, worker)
        with self.rpc_lock:
            previous = self.rpc_calls.get(service_name)
            if previous is not None and not previous[0].is_set():
                raise RuntimeError(
                    "service {} has an unresolved earlier transaction".format(
                        service_name
                    )
                )
            self.rpc_calls[service_name] = entry
        invocation_problem = ""
        invocation_start_interrupted = False
        if start_transaction is not None or release_cancellable:
            # This lock is shared with both cancellation latches. Therefore
            # the linearization is explicit: either the RPC worker starts
            # first, or cancellation wins and no post-cancel side effect is
            # issued.
            with self.start_state_lock:
                if release_cancellable:
                    invocation_problem = self._release_cancel_reason_locked()
                    if invocation_problem:
                        invocation_problem = (
                            "{}; RELEASE was not invoked".format(invocation_problem)
                        )
                if not invocation_problem and start_transaction is not None:
                    invocation_problem = self._start_interrupt_reason_locked(
                        start_transaction, time.monotonic()
                    )
                    invocation_start_interrupted = bool(invocation_problem)
                if not invocation_problem:
                    worker.start()
        else:
            worker.start()
        if invocation_problem:
            with self.rpc_lock:
                if self.rpc_calls.get(service_name) is entry:
                    self.rpc_calls.pop(service_name, None)
            detail = "{} at {} invocation boundary".format(
                invocation_problem, service_name
            )
            if invocation_start_interrupted:
                raise _StartInterrupted(detail)
            raise RuntimeError(detail)

        while not done.is_set():
            if start_transaction is not None:
                self._check_start_transaction(
                    start_transaction, "{} response wait".format(service_name)
                )
            if release_cancellable:
                self._check_release_cancellation(
                    "{} response wait".format(service_name),
                    outcome_unknown=True,
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError(
                    "service {} response exceeded its {:.3f}s wall-time bound; "
                    "transaction outcome is unknown".format(
                        service_name, effective_timeout_sec
                    )
                )
            done.wait(min(_INTERRUPT_POLL_SEC, remaining))
        if release_cancellable:
            self._check_release_cancellation(
                "{} response boundary".format(service_name),
                outcome_unknown=True,
            )
        with self.rpc_lock:
            if self.rpc_calls.get(service_name) is entry:
                self.rpc_calls.pop(service_name, None)
        if start_transaction is not None:
            self._check_start_transaction(
                start_transaction, "{} response boundary".format(service_name)
            )
        if "error" in result:
            raise RuntimeError(
                "service {} failed: {}".format(service_name, result["error"])
            )
        if "response" not in result:
            raise RuntimeError(
                "service {} returned without a response".format(service_name)
            )
        return result["response"]

    def _call_stage(self, action, start_transaction=None):
        request = StagePlanRequest()
        request.plan_id = self.plan.plan_id
        request.plan_hash = self.plan.plan_hash
        request.uav_index = action.uav_index
        request.segments = [self._segment_message(item) for item in action.segments]
        try:
            response = self._wait_and_call(
                self.stage_template.format(uav=action.uav_index),
                StagePlan,
                request,
                start_transaction=start_transaction,
                timeout_sec=self.service_timeout_sec,
            )
            return bool(response.accepted), response.staged_plan_hash, response.reason
        except _StartInterrupted:
            raise
        except (rospy.ROSException, rospy.ServiceException, RuntimeError) as exc:
            return False, "", str(exc)

    def _call_commit(self, action, start_transaction=None):
        request = CommitPlanRequest(
            plan_id=self.plan.plan_id,
            plan_hash=self.plan.plan_hash,
            uav_index=action.uav_index,
        )
        try:
            response = self._wait_and_call(
                self.commit_template.format(uav=action.uav_index),
                CommitPlan,
                request,
                start_transaction=start_transaction,
                timeout_sec=self.service_timeout_sec,
            )
            return bool(response.accepted), response.committed_plan_hash, response.reason
        except _StartInterrupted:
            raise
        except (rospy.ROSException, rospy.ServiceException, RuntimeError) as exc:
            return False, "", str(exc)

    def _call_release(self, action, start_transaction=None):
        request = ReleaseRequest(
            plan_id=self.plan.plan_id,
            plan_hash=self.plan.plan_hash,
            uav_index=action.uav_index,
            generation=0,
        )
        try:
            response = self._wait_and_call(
                self.release_template.format(uav=action.uav_index),
                Release,
                request,
                start_transaction=start_transaction,
                timeout_sec=self.release_service_timeout_sec,
                release_cancellable=True,
            )
            return bool(response.accepted), response.reason
        except _StartInterrupted:
            raise
        except (rospy.ROSException, rospy.ServiceException, RuntimeError) as exc:
            return False, str(exc)

    def _call_directive(self, action):
        request = DirectiveRequest(
            plan_id=self.plan.plan_id,
            plan_hash=self.plan.plan_hash,
            uav_index=action.uav_index,
            directive=_DIRECTIVE_VALUES[action.directive],
            reason=action.reason,
        )
        try:
            response = self._wait_and_call(
                self.directive_template.format(uav=action.uav_index),
                Directive,
                request,
                timeout_sec=self.service_timeout_sec,
            )
            if not response.accepted:
                rospy.logerr(
                    "uav%d rejected %s directive: %s",
                    action.uav_index,
                    action.directive,
                    response.reason,
                )
            return bool(response.accepted)
        except (rospy.ROSException, rospy.ServiceException, RuntimeError) as exc:
            rospy.logerr(
                "uav%d %s directive call failed: %s",
                action.uav_index,
                action.directive,
                exc,
            )
            return False

    def _execute_directives(self, actions):
        accepted = True
        for action in actions:
            if action.kind == "DIRECTIVE":
                accepted = self._call_directive(action) and accepted
        return accepted

    def _execute_directives_concurrently(self, actions):
        """Fan out fail-closed RETURN/CANCEL directives with a wall bound."""

        directives = [action for action in actions if action.kind == "DIRECTIVE"]
        if not directives:
            return True
        outcomes = [False] * len(directives)

        def invoke(offset, action):
            outcomes[offset] = self._call_directive(action)

        workers = [
            threading.Thread(
                target=invoke,
                args=(offset, action),
                name="fleet_fail_closed_uav{}".format(action.uav_index),
                daemon=True,
            )
            for offset, action in enumerate(directives)
        ]
        for worker in workers:
            worker.start()
        join_deadline = time.monotonic() + self.service_timeout_sec + 0.25
        for worker in workers:
            worker.join(max(0.0, join_deadline - time.monotonic()))
        for offset, worker in enumerate(workers):
            if worker.is_alive():
                rospy.logerr(
                    "fail-closed directive worker for uav%d exceeded its wall bound",
                    directives[offset].uav_index,
                )
                outcomes[offset] = False
        # The core marks collision and landing transactions optimistically so
        # a slow status callback cannot duplicate an acknowledged command.
        # Commit each result while the outer operation_lock still excludes the
        # next tick; unknown/timed-out outcomes roll the marker back and are
        # retried idempotently from subsequent status.
        with self.lock:
            for action, accepted in zip(directives, outcomes):
                self.core.record_directive_result(
                    action, bool(accepted), time.monotonic()
                )
        return all(outcomes)

    def _execute_release(self, action, start_transaction=None):
        if start_transaction is not None:
            self._check_start_transaction(
                start_transaction, "uav{} RELEASE call".format(action.uav_index)
            )
        accepted, reason = self._call_release(action, start_transaction)
        if start_transaction is not None:
            self._check_start_transaction(
                start_transaction, "uav{} RELEASE response".format(action.uav_index)
            )
        # Close the final response-to-core-commit race under the same lock as
        # _request_release_cancel(). Either a successful RELEASE result is
        # committed first, or cancellation wins and the result is recorded as
        # false/unknown before coordinated RETURN is emitted.
        with self.start_state_lock:
            cancellation_reason = self._release_cancel_reason_locked()
            if cancellation_reason and accepted:
                accepted = False
                reason = (
                    "{} at uav{} RELEASE result commit; RELEASE transaction "
                    "outcome is unknown".format(
                        cancellation_reason, action.uav_index
                    )
                )
            with self.lock:
                transition = self.core.record_release_result(
                    action.uav_index, accepted, reason, time.monotonic()
                )
                if accepted and self.mission_sim_start_sec is None:
                    simulation_now = rospy.Time.now().to_sec()
                    if not math.isfinite(simulation_now) or simulation_now <= 0.0:
                        transition = self.core.retry_return(
                            time.monotonic(),
                            "first RELEASE succeeded but ROS simulation time is unavailable",
                        )
                    else:
                        self.mission_sim_start_sec = simulation_now
        if start_transaction is not None:
            # Never let a cancellation exception discard safety actions that
            # record_release_result already generated. The fan-out is
            # idempotent; the interrupted outer path may safely retry it.
            self._execute_directives_concurrently(transition.actions)
            self._check_start_transaction(
                start_transaction, "uav{} RELEASE commit".format(action.uav_index)
            )
        else:
            # A normal tick can also discover an unknown late RELEASE outcome.
            # Fan out its coordinated RETURN within one service-time budget so
            # an operator safety RPC is not held behind three serial waits.
            self._execute_directives_concurrently(transition.actions)
        return transition

    def _await_prearm_transition(self, operation, start_transaction):
        """Wait only while the core's monotonic bounded prearm hold is active."""

        announced = False
        while True:
            self._check_start_transaction(
                start_transaction, "prearm {}".format(operation.__name__)
            )
            with self.lock:
                transition = operation(time.monotonic())
                snapshot = self.core.snapshot()
            self._check_start_transaction(
                start_transaction, "prearm {} result".format(operation.__name__)
            )
            if transition.accepted or not snapshot.prearm_hold_active:
                if announced and snapshot.prearm_hold_outcome == "RECOVERED":
                    rospy.loginfo(
                        "fleet prearm readiness hold recovered; resuming %s",
                        snapshot.operational_phase,
                    )
                return transition
            if not announced:
                announced = True
                rospy.logwarn(
                    "fleet prearm readiness hold active in %s for uav%s; "
                    "monotonic deadline=%.6f",
                    snapshot.operational_phase,
                    ",".join(str(value) for value in snapshot.prearm_hold_uav_indices),
                    snapshot.prearm_hold_deadline,
                )
            # Wall sleep is intentional: /clock may pause, whereas the safety
            # deadline and status receipt timestamps use time.monotonic().
            start_transaction.cancel_event.wait(_INTERRUPT_POLL_SEC)

    def _start_failure_response(self, transition):
        self._execute_directives_concurrently(transition.actions)
        self._publish_progress()
        return TriggerResponse(False, transition.reason)

    def _fail_interrupted_start(self, reason):
        with self.lock:
            # The RELEASE result may already have moved the core to RETURNING
            # immediately before cancellation was observed. Re-fanout the
            # idempotent command in that state instead of dropping it as
            # "already active".
            transition = self.core.retry_return(time.monotonic(), reason)
        self._execute_directives_concurrently(transition.actions)
        self._publish_progress()
        detail = reason
        if transition.reason and transition.reason != reason:
            detail = "{}; {}".format(reason, transition.reason)
        return TriggerResponse(False, detail)

    def _run_start_transaction(self, transaction):
        transition = self._await_prearm_transition(self.core.begin, transaction)
        if (
            not transition.accepted
            or len(transition.actions) != 3
            or any(action.kind != "STAGE" for action in transition.actions)
        ):
            return self._start_failure_response(transition)

        for action in transition.actions:
            self._check_start_transaction(
                transaction, "uav{} STAGE call".format(action.uav_index)
            )
            accepted, returned_hash, reason = self._call_stage(action, transaction)
            self._check_start_transaction(
                transaction, "uav{} STAGE response".format(action.uav_index)
            )
            with self.lock:
                outcome = self.core.record_stage_result(
                    action.uav_index,
                    accepted,
                    returned_hash,
                    reason,
                    time.monotonic(),
                )
            self._check_start_transaction(
                transaction, "uav{} STAGE commit".format(action.uav_index)
            )
            if not outcome.accepted:
                return self._start_failure_response(outcome)

        transition = self._await_prearm_transition(
            self.core.begin_commit, transaction
        )
        if (
            not transition.accepted
            or len(transition.actions) != 3
            or any(action.kind != "COMMIT" for action in transition.actions)
        ):
            return self._start_failure_response(transition)
        for action in transition.actions:
            self._check_start_transaction(
                transaction, "uav{} COMMIT call".format(action.uav_index)
            )
            accepted, returned_hash, reason = self._call_commit(action, transaction)
            self._check_start_transaction(
                transaction, "uav{} COMMIT response".format(action.uav_index)
            )
            with self.lock:
                outcome = self.core.record_commit_result(
                    action.uav_index,
                    accepted,
                    returned_hash,
                    reason,
                    time.monotonic(),
                )
            self._check_start_transaction(
                transaction, "uav{} COMMIT commit".format(action.uav_index)
            )
            if not outcome.accepted:
                return self._start_failure_response(outcome)

        transition = self._await_prearm_transition(
            self.core.start_release, transaction
        )
        if (
            not transition.accepted
            or len(transition.actions) != 1
            or transition.actions[0].kind != "RELEASE"
        ):
            return self._start_failure_response(transition)
        outcome = self._execute_release(transition.actions[0], transaction)
        self._check_start_transaction(transaction, "fleet-start completion")
        self._publish_progress()
        return TriggerResponse(outcome.accepted, outcome.reason)

    def _start_cb(self, _request):
        transaction = self._new_start_transaction()
        acquired = False
        activated = False
        try:
            self._acquire_start_operation(transaction)
            acquired = True
            self._activate_start_transaction(transaction)
            activated = True
            self._check_start_transaction(transaction, "fleet-start entry")
            return self._run_start_transaction(transaction)
        except _StartInterrupted as exc:
            if acquired:
                return self._fail_interrupted_start(str(exc))
            return TriggerResponse(False, str(exc))
        finally:
            if activated:
                self._deactivate_start_transaction(transaction)
            if acquired:
                self.operation_lock.release()

    def _return_cb(self, _request):
        self._request_release_cancel(
            "operator requested fleet return during release"
        )
        cancelled_start = self._request_start_cancel(
            "operator requested fleet return during start"
        )
        with self.operation_lock:
            if self.shutdown_event.is_set() or rospy.is_shutdown():
                return TriggerResponse(False, "fleet coordinator is shutting down")
            with self.lock:
                snapshot = self.core.snapshot()
                if snapshot.phase == "RETURNING":
                    # Re-fanout an idempotent operator RETURN without turning
                    # a normal requested return into a qualification failure.
                    transition = self.core.retry_return(
                        time.monotonic(),
                        "operator requested fleet return",
                        latch_failure=snapshot.failure_latched,
                    )
                else:
                    transition = self.core.force_return(
                        time.monotonic(), "operator requested fleet return"
                    )
            self._execute_directives_concurrently(transition.actions)
            self._publish_progress()
            if cancelled_start and not transition.accepted:
                return TriggerResponse(
                    True,
                    "fleet start cancellation completed; {}".format(
                        transition.reason
                    ),
                )
            return TriggerResponse(transition.accepted, transition.reason)

    def _publish_progress(self):
        with self.lock:
            snapshot = self.core.snapshot()
        message = FleetProgress()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = self.plan.frame_id
        message.plan_id = self.plan.plan_id
        message.plan_hash = self.plan.plan_hash
        message.phase = snapshot.phase
        message.authorized = snapshot.authorized
        message.started = snapshot.started
        message.failure_latched = snapshot.failure_latched
        message.reason = snapshot.reason
        mission_elapsed = 0.0
        if self.mission_sim_start_sec is not None:
            mission_elapsed = max(
                0.0, rospy.Time.now().to_sec() - self.mission_sim_start_sec)
        search_remaining = max(
            0.0, self.search_time_limit_sec - mission_elapsed)
        remaining_by_uav = []
        for status in snapshot.statuses:
            remaining_by_uav.append(
                self.route_length_by_uav[status.uav_index]
                * max(0.0, 1.0 - status.progress_ratio)
                / self.planned_cruise_speed_mps)
        route_remaining = max(remaining_by_uav) if remaining_by_uav else 0.0
        optional_budget = max(
            0.0,
            search_remaining - route_remaining - self.optional_task_margin_sec,
        )
        message.mission_elapsed_sec = mission_elapsed
        message.search_remaining_sec = search_remaining
        message.route_remaining_sec = route_remaining
        message.optional_task_budget_sec = optional_budget
        message.landing_reserve_sec = self.landing_reserve_sec
        message.takeoff_order = list(self.plan.takeoff_order)
        message.landing_order = list(self.plan.landing_order)
        rows = []
        for status in snapshot.statuses:
            row = FleetUavStatus()
            row.header.stamp = message.header.stamp
            row.header.frame_id = self.plan.frame_id
            row.plan_id = status.plan_id
            row.plan_hash = status.plan_hash
            row.uav_index = status.uav_index
            row.lane_id = status.lane_id
            row.segment_id = status.segment_id
            row.generation = status.generation
            row.mission_state = status.mission_state
            row.progress_ratio = status.progress_ratio
            row.connected = status.connected
            row.healthy = status.healthy
            row.armed = status.armed
            row.landed = status.landed
            row.origin_clear = status.origin_clear
            row.transform_ready = status.transform_ready
            row.perception_ready = status.perception_ready
            row.preflight_ready = status.preflight_ready
            row.preflight_stable_sec = status.preflight_stable_sec
            row.position_map.x = status.position_x
            row.position_map.y = status.position_y
            row.position_map.z = status.position_z
            row.failure_reason = status.failure_reason
            rows.append(row)
        message.vehicles = rows
        self.progress_pub.publish(message)

    def _tick(self, _event):
        if self.shutdown_event.is_set():
            return
        if not self.operation_lock.acquire(False):
            self._publish_progress()
            return
        try:
            if self.shutdown_event.is_set() or rospy.is_shutdown():
                return
            with self.lock:
                transition = None
                if self.mission_sim_start_sec is not None:
                    simulation_now = rospy.Time.now().to_sec()
                    elapsed = simulation_now - self.mission_sim_start_sec
                    if not math.isfinite(elapsed) or elapsed < 0.0:
                        transition = self.core.retry_return(
                            time.monotonic(),
                            "ROS simulation mission clock is invalid or moved backwards",
                        )
                    else:
                        budget = self.core.enforce_mission_budget(elapsed)
                        if budget.actions or not budget.accepted:
                            transition = budget
                if transition is None:
                    transition = self.core.tick(time.monotonic())
            releases = [
                action for action in transition.actions if action.kind == "RELEASE"
            ]
            directives = [
                action for action in transition.actions if action.kind == "DIRECTIVE"
            ]
            for action in releases:
                self._execute_release(action)
            if directives:
                accepted = self._execute_directives_concurrently(directives)
                fallback_actions = ("HOLD", "RESUME")
                rejected_safety_action = next(
                    (
                        action
                        for action in directives
                        if action.directive in fallback_actions
                    ),
                    None,
                )
                if not accepted and rejected_safety_action is not None:
                    with self.lock:
                        fallback = self.core.retry_return(
                            time.monotonic(),
                            "uav{} rejected safety directive {}".format(
                                rejected_safety_action.uav_index,
                                rejected_safety_action.directive,
                            ),
                        )
                    self._execute_directives_concurrently(fallback.actions)
            self._publish_progress()
        finally:
            self.operation_lock.release()

    def _wall_task_error(self, error):
        """Fail closed if the monotonic control loop itself terminates."""

        rospy.logfatal("fleet wall-clock control task stopped: %s", error)
        if self.shutdown_event.is_set() or rospy.is_shutdown():
            return
        self._request_release_cancel(
            "fleet release cancelled because the wall-clock control task failed"
        )
        self._request_start_cancel(
            "fleet start cancelled because the wall-clock control task failed"
        )
        with self.operation_lock:
            if self.shutdown_event.is_set() or rospy.is_shutdown():
                return
            try:
                with self.lock:
                    # The tick that observed RELEASE cancellation already
                    # attempted one RETURN fan-out.  Retry it here because a
                    # fatal wall-task path will not provide another tick if a
                    # directive outcome was unknown.
                    transition = self.core.retry_return(
                        time.monotonic(),
                        "fleet wall-clock control task failed: {}".format(error),
                    )
                self._execute_directives_concurrently(transition.actions)
                self._publish_progress()
            except Exception as fallback_error:
                rospy.logfatal(
                    "fleet wall-clock failure fallback also failed: %s",
                    fallback_error,
                )

    def shutdown(self):
        if self.shutdown_event.is_set():
            return
        self._request_release_cancel("fleet coordinator shutdown")
        self._request_start_cancel("fleet coordinator shutdown")
        # A coordinator can be stopped independently of the per-UAV mission
        # nodes.  Issue one bounded coordinated return before disabling the
        # wall task; relying only on each node's later process-shutdown hook
        # would leave a gap when this process alone exits.
        acquired = self.operation_lock.acquire(
            timeout=(
                self.release_service_timeout_sec
                + self.service_timeout_sec
                + 0.75
            )
        )
        if acquired:
            try:
                with self.lock:
                    # Shutdown stops future retry ticks, so deliberately
                    # re-fanout idempotent RETURN if cancellation already put
                    # the core in RETURNING while this method waited.
                    transition = self.core.retry_return(
                        time.monotonic(), "fleet coordinator shutdown"
                    )
                self._execute_directives_concurrently(transition.actions)
                self._publish_progress()
            except Exception as exc:
                rospy.logerr("fleet shutdown return fanout failed: %s", exc)
            finally:
                self.operation_lock.release()
        else:
            rospy.logerr(
                "fleet shutdown could not acquire the operation lock within its wall bound"
            )
        self.shutdown_event.set()
        task = getattr(self, "tick_task", None)
        if task is not None:
            task.request_stop()
            if not task.close(3.0):
                rospy.logerr("fleet wall-clock control task did not stop")


def main():
    rospy.init_node("zhihang_fleet_control")
    FleetControlNode()
    rospy.spin()


if __name__ == "__main__":
    main()
