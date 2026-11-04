# zhihang_fleet_manager

完整 P2 三机执行与 evidence 流程见工作空间
[`docs/P0_P2_IMPLEMENTATION_REPORT.md`](../../docs/P0_P2_IMPLEMENTATION_REPORT.md)。

This package contains ROS-independent coverage, shadow-coordination, and P2
two-phase dispatch cores plus two deliberately separate ROS adapters.  Neither
adapter publishes MAVROS, XTDrone, Gazebo, or competition result topics.

The planner accepts only an explicitly verified rectangular boundary.  It
divides that boundary into three non-overlapping strips, generates a
boustrophedon route in each strip, keeps route endpoints away from the outer
turn boundary, and resamples every segment to at most 50 metres.

No competition boundary is embedded in the package.  A caller must provide the
four boundary coordinates, `frame_id`, `verified=True`, and a non-empty
`verification_ref` obtained from the现场/manual verification workflow.

```python
from zhihang_fleet_manager.coverage_planner import (
    CoverageParameters,
    RectangleBoundary,
    plan_three_uav_coverage,
)

boundary = RectangleBoundary(
    x_min=...,
    x_max=...,
    y_min=...,
    y_max=...,
    frame_id="map",
    verified=True,
    verification_ref="boundary-audit-2026-...",
)
plan = plan_three_uav_coverage(
    boundary,
    CoverageParameters(
        lane_spacing_m=...,
        endpoint_margin_m=...,
        cruise_speed_mps=...,
        partition_axis="x",
    ),
)
```

`estimated_makespan_sec` is a geometry-only traversal estimate: it includes
lane and turn-connector distances divided by cruise speed, but excludes takeoff,
transit from home, active review, return and landing.

## Bounded active revisit planning

`adaptive_revisit.py` ranks cells using five observable inputs: incomplete
coverage, observation age, target occlusion, localization uncertainty, and an
unresolved-target flag.  It then assigns each selected cell to the healthy UAV
with the earliest predicted finish after that UAV's already committed route.
The planner is deterministic, limits the number of added tasks per UAV, and
rejects every detour that would enter the configured landing-time reserve.

This is currently a tested planning core, not an airborne route-replacement
interface.  It cannot publish control topics.  Connecting its output to a live
mission remains a separate fail-closed integration step: only not-yet-started
lane tails may be moved, every revised plan needs a new generation/hash, and
all affected UAVs must acknowledge it before execution.

## Three-UAV coordination shadow

`fleet_coordinator.py` adds deterministic task ownership, stale-status
detection, a bounded failure grace period, least-loaded reassignment and a
per-task reassignment limit.  It does not produce vehicle commands.

The checked-in ROS profile is monitor-only because the competition search
boundary has not yet been verified in the current environment:

```bash
roslaunch zhihang_fleet_manager three_uav_coordination_shadow.launch
```

It publishes only `/team/fleet_shadow/status` and
`/team/fleet_shadow/assignments`.  The latter is explicitly
`actionable=false`, and remains empty until a separate audited configuration
sets `planning_enabled=true` with a verified boundary and non-empty
`verification_ref`.  The shadow monitor treats an armed vehicle or a
control-authorized adapter as a safety violation.

## Authorized P2 fleet control foundation

`fleet_control_core.py` fixes the P2 multirotor development plan to the audited
`map` envelope: x endpoints 120/1880 m, three Y bands
`[-900,-300]`, `[-300,300]`, `[300,900]`, eight centred 75 m lanes per band,
and a 26 m search altitude.  UAV 2 owns the lower band, UAV 1 the middle band,
and UAV 0 the upper band.  Transit layers are 38/30/34 m respectively.

The core stages the same SHA256-addressed plan on all vehicles, requires all
three stage acknowledgements, then requires all three commit acknowledgements
before releasing takeoff in order uav1, uav0, uav2.  Landing clearance follows
the same order.  P2 intentionally performs no airborne reassignment: any stale,
hard-unhealthy, transform-lost, or airborne perception-lost vehicle causes a
RETURN directive to all three vehicles. RETURN/CANCEL fanout is concurrent, so
a slow first service cannot delay the other aircraft by another service-timeout
per vehicle. During an acknowledged RETURN, perception loss remains a latched
qualification failure but does not block safe landing; an airborne hard fault,
stale/disconnected evidence, or non-terminal ground flags still block the next
landing clearance. Directive bookkeeping is rolled back after rejected or
unknown RPC outcomes so LAND_CLEARANCE/HOLD/RESUME can converge idempotently.
An operator-requested RETURN is non-failing and remains non-failing across
repeated idempotent RETURN fan-outs; only a pre-existing safety failure or an
unknown/failed safety transaction may latch the failure bit.

The per-UAV adapter builds a fresh return corridor from the observed pose for
every mid-route RETURN: climb on the assigned 30/34/38 m layer, use independent
x=80/120/80 m corridors, then hold at map positions `(5,55)`, `(45,0)`, and
`(5,-55)` for UAV 0/1/2.  These points remain inside the official 100 m landing
circle, more than 50 m from the currently active landing site, and less than a
50 m command step from each aircraft's home. The path is bounded to 128 points
and resampled to no more than 50 m per command, preserving the independent
60 m target-step sanitizer even from the far edge of the search area.

There is one deliberately narrow, bounded prearm-readiness exception for
low-resource GUI runs. If, and only if, an adapter is freshly observed as
connected, hard healthy, transform ready, landed, disarmed, and in `READY`,
`SHADOW_READY`, `WAIT_READY`, `PRESTREAM`, `SET_OFFBOARD`, or `PREARM_HOLD`, a
`perception_ready=false` report enters a fifteen-second monotonic hold. During
sequential RELEASE, and only after at least one RELEASE was positively
acknowledged, an unreleased adapter satisfying the same hard-health and
ground-state contract may also enter this hold for a transient
`preflight_ready=false` report or an incomplete stability interval. Initial
START, STAGE, COMMIT and the first RELEASE remain strict for those preflight
fields. An adapter whose RELEASE boundary was already crossed is exempt only
from the pre-arm-only fields; its connection, status freshness, transform,
plan, perception and hard health remain enforced. An armed or airborne UAV
which has not crossed its RELEASE boundary is always a hard fault.

The dispatcher publishes `phase=PREARM_HOLD`, the affected UAV indices,
elapsed time and exact deadline in its progress reason, emits no release
action, and does not latch failure. Recovery before the exact deadline must
again prove both `preflight_ready` and the full stability interval before the
next RELEASE. Changing either the affected UAV or dropout reason never extends
the original deadline. The exact deadline is failure: a fully grounded fleet
is cancelled, while a fleet already in sequential release is returned. A hard
fault, stale/disconnected status, or ineligible perception loss bypasses this
grace and immediately returns the fleet.

A prearm-readiness hold suppresses only the next RELEASE; it never suppresses
airborne separation monitoring. A critical `<15 m` horizontal/`<3 m` vertical
pair still returns the fleet immediately, while a `<30 m` pair emits the
existing collision HOLD. Once emitted, that collision HOLD is itself a RELEASE
barrier through the 30--50 m warning band. Separation above 50 m emits RESUME
alone, and the next UAV can be released no earlier than the following tick.

`FleetUavStatus.healthy` is therefore a hard-health contract independent of
`perception_ready`. An adapter that clears `healthy` merely because perception
is false cannot use this grace (and is intentionally treated as hard unhealthy).
Ground readiness is a separate typed contract: `preflight_ready` is true only
while the complete local preflight remains satisfied continuously for the
adapter's configured duration, and `preflight_stable_sec` reports that current
uninterrupted interval. START, COMMIT, and each still-grounded RELEASE barrier
require both readiness and at least `preflight_stable_duration_sec: 4.0`;
armed/airborne vehicles are deliberately exempt from this pre-arm-only check.
The bound is configured by the compatibility parameter
`prearm_perception_hold_sec: 30.0`. Before the first RELEASE this remains the
bounded transaction limit. After sequential release begins, the separate
`sequential_release_prearm_hold_sec: 60.0` limit accommodates rotor-wash and
Gazebo ground-contact settling before the next vehicle's complete four-second
ground-motion requalification, without relaxing any position or velocity
threshold. The core
uses caller-supplied monotonic timestamps and rejects time
reversal; the ROS adapter supplies `time.monotonic()` even when `/clock`
pauses.

The ROS adapter also gives every `/team/fleet/start` request one monotonic
forward-transaction deadline. Metadata-only STAGE/COMMIT and every idempotent DIRECTIVE
retain the common `service_timeout_sec: 2.0` wall budget. RELEASE alone uses
`release_service_timeout_sec: 8.0`, because the adapter starts and acknowledges
its prearm transaction inside that service; the node applies a separate 10 s
hard cap to this value. The checked-in `start_transaction_timeout_sec: 115.0`
covers three possible thirty-second prearm holds, six two-second metadata RPCs,
one eight-second RELEASE and five seconds of bounded scheduling overhead.
The release budget must remain strictly below the enclosing start-transaction
budget, and the node rejects a start budget above its 120-second hard cap. The
P2 campaign runner's 120 s client timeout remains strictly outside the 115 s
forward-transaction deadline. The 115 s bound excludes a subsequent concurrent
fail-closed fan-out, which has its own `2.0 + 0.25 s` bound; therefore
`115 + 2 + 0.25 < 120` still keeps the full bounded failure response inside the
runner client timeout. An operator
`/team/fleet/return_home`, node shutdown, or wall-task failure requests start
cancellation before waiting for the serialized operation lock. Service
registration, response waits and prearm waits poll that cancellation; no later
STAGE, COMMIT or RELEASE is issued after it is observed.  Any interrupted
start fans out the core's RETURN/CANCEL directives concurrently. A timed-out
RPC worker is never duplicated while its outcome remains unresolved.

RETURN, coordinator shutdown, and a fatal wall-task callback also latch a
one-way RELEASE cancellation before waiting for the serialized operation lock.
Only RELEASE observes this latch: its service-registration and response waits
poll it at no more than 50 ms intervals, and its worker-start decision is
linearized under the same lock that sets the latch. If cancellation wins before
invocation, RELEASE is not called; if it wins after invocation, the manager
treats the remote outcome as unknown and records a failed release. Both cases
flow through the existing concurrent fleet RETURN, while the per-UAV adapter's
reservation epoch prevents a late release handler from entering
`controller.begin()`. STAGE, COMMIT, and DIRECTIVE retain their existing
cancellation semantics and two-second budgets. Shutdown allows the bounded
RELEASE plus concurrent DIRECTIVE budgets when acquiring the operation lock.

The typed contract is in `zhihang_fleet_msgs`.  Each implemented per-UAV route
adapter provides these services and status topic:

```text
/team/uavN/fleet/stage_plan    zhihang_fleet_msgs/StagePlan
/team/uavN/fleet/commit_plan   zhihang_fleet_msgs/CommitPlan
/team/uavN/fleet/release       zhihang_fleet_msgs/Release
/team/uavN/fleet/directive     zhihang_fleet_msgs/Directive
/team/uavN/fleet/status        zhihang_fleet_msgs/FleetUavStatus
```

The control launch is independent of the shadow launch and is disabled by
default:

```bash
roslaunch zhihang_fleet_manager three_uav_control.launch
```

That command only publishes `/team/fleet/progress`; calls to
`/team/fleet/start` and `/team/fleet/return_home` fail locally without calling
any vehicle service.  Dispatch requires the explicit immutable token:

```bash
roslaunch zhihang_fleet_manager three_uav_control.launch \
  fleet_authorization:=DISPATCH_STANDARD_VTOL_FLEET_012
```

Do not authorize this node until all three per-UAV route adapters, independent
watchdogs, frozen map-to-local transforms, and perception health publishers have
been implemented and qualified.  The current launch deliberately does not
start those components.
