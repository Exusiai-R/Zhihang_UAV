import math
import unittest

from zhihang_fleet_manager.fleet_control_core import (
    AUTHORIZATION_TOKEN,
    FleetDispatchCore,
    UavControlStatus,
    build_p2_full_coverage_plan,
    maximum_segment_length,
    route_length_by_uav,
    validate_release_start_timeouts,
)


def status(index, now, **updates):
    values = {
        "mission_state": "READY",
        "connected": True,
        "healthy": True,
        "armed": False,
        "landed": True,
        "origin_clear": False,
        "transform_ready": True,
        "perception_ready": True,
        "preflight_ready": True,
        "preflight_stable_sec": 4.0,
        "position_x": float(index * 100),
        "position_y": 0.0,
        "position_z": 26.0,
    }
    values.update(updates)
    return UavControlStatus(index, now, **values)


def ready_core(**core_kwargs):
    plan = build_p2_full_coverage_plan()
    core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN, **core_kwargs)
    for index in range(3):
        core.observe(status(index, 0.0))
    return plan, core


def core_after_first_release(**core_kwargs):
    plan, core = ready_core(**core_kwargs)
    staged = core.begin(0.0)
    for action in staged.actions:
        core.record_stage_result(
            action.uav_index, True, plan.plan_hash, "staged", 0.0
        )
    committed = core.begin_commit(0.0)
    for action in committed.actions:
        core.record_commit_result(
            action.uav_index, True, plan.plan_hash, "committed", 0.0
        )
    first = core.start_release(0.0)
    assert [(action.kind, action.uav_index) for action in first.actions] == [
        ("RELEASE", 1)
    ]
    assert core.record_release_result(1, True, "released", 0.0).accepted
    return plan, core


def core_after_two_releases(**core_kwargs):
    plan, core = core_after_first_release(**core_kwargs)
    core.observe(
        status(
            1,
            0.1,
            mission_state="TRANSIT",
            armed=True,
            landed=False,
            origin_clear=True,
        )
    )
    core.observe(status(0, 0.1, mission_state="WAIT_READY"))
    core.observe(status(2, 0.1, mission_state="WAIT_READY"))
    second = core.tick(0.1)
    assert [(action.kind, action.uav_index) for action in second.actions] == [
        ("RELEASE", 0)
    ]
    assert core.record_release_result(0, True, "released", 0.1).accepted
    return plan, core


def commit_and_release_all(plan, core):
    transition = core.begin(0.0)
    for action in transition.actions:
        result = core.record_stage_result(
            action.uav_index, True, plan.plan_hash, "staged", 0.0
        )
        assert result.accepted
    transition = core.begin_commit(0.0)
    for action in transition.actions:
        result = core.record_commit_result(
            action.uav_index, True, plan.plan_hash, "committed", 0.0
        )
        assert result.accepted
    transition = core.start_release(0.0)
    assert transition.actions[0].uav_index == 1
    core.record_release_result(1, True, "released", 0.0)
    for index in range(3):
        core.observe(
            status(
                index,
                0.5,
                armed=index == 1,
                landed=index != 1,
                origin_clear=index == 1,
            )
        )
    transition = core.tick(0.5)
    assert transition.actions[0].uav_index == 0
    core.record_release_result(0, True, "released", 0.5)
    for index in range(3):
        core.observe(
            status(
                index,
                1.0,
                armed=index in (0, 1),
                landed=index == 2,
                origin_clear=index in (0, 1),
            )
        )
    transition = core.tick(1.0)
    assert transition.actions[0].uav_index == 2
    core.record_release_result(2, True, "released", 1.0)
    for index in range(3):
        core.observe(status(index, 1.1, armed=True, landed=False, origin_clear=True))


class P2CoveragePlanTest(unittest.TestCase):
    def test_geometry_mapping_spacing_altitudes_and_hash_are_fixed(self):
        first = build_p2_full_coverage_plan()
        second = build_p2_full_coverage_plan()
        self.assertEqual(first.plan_hash, second.plan_hash)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.takeoff_order, (1, 0, 2))
        self.assertEqual(first.landing_order, (1, 0, 2))
        self.assertEqual(sum(len(value) for value in first.segments_by_uav.values()), 33)
        self.assertLessEqual(maximum_segment_length(first), 50.0 + 1e-9)

        expected_bands = {2: (-900.0, -300.0), 1: (-300.0, 300.0), 0: (300.0, 900.0)}
        expected_transit = {0: 34.0, 1: 30.0, 2: 38.0}
        expected_physical_order = {
            0: (0, 1, 3, 6, 7, 5, 4, 2),
            1: (7, 6, 3, 1, 0, 2, 4, 5),
            2: (7, 6, 4, 1, 0, 2, 3, 5),
        }
        for index, (lower, upper) in expected_bands.items():
            segments = first.segments_by_uav[index]
            self.assertEqual([item.lane_id for item in segments], list(range(11)))
            lane_y = []
            for lane_id, segment in enumerate(segments[:8]):
                self.assertEqual(segment.frame_id, "map")
                self.assertEqual(segment.transit_altitude_m, expected_transit[index])
                self.assertTrue(all(point.z == 26.0 for point in segment.points))
                physical_lane_id = expected_physical_order[index][lane_id]
                long_y = lower + (physical_lane_id + 0.5) * 75.0
                lane_y.append(long_y)
                self.assertTrue(any(math.isclose(point.y, long_y) for point in segment.points))
                self.assertTrue(all(120.0 <= point.x <= 1880.0 for point in segment.points))
                self.assertTrue(all(lower <= point.y <= upper for point in segment.points))
            self.assertEqual(
                [round((value - lower) / 75.0 - 0.5) for value in lane_y],
                list(expected_physical_order[index]),
            )
            for cross_index, segment in enumerate(segments[8:]):
                expected_x = 200.0 + 200.0 * (index + 3 * cross_index)
                self.assertTrue(any(math.isclose(point.x, expected_x)
                                    for point in segment.points))
                self.assertTrue(any(math.isclose(point.y, -900.0)
                                    for point in segment.points))
                self.assertTrue(any(math.isclose(point.y, 900.0)
                                    for point in segment.points))

        # The first four visits span every other physical lane across each
        # complete band, preventing a random mover from waiting until the last
        # quarter of the mission merely because it spawned near one edge.
        for index, (lower, _upper) in expected_bands.items():
            early_y = []
            for lane_id in range(4):
                physical = expected_physical_order[index][lane_id]
                expected_y = lower + (physical + 0.5) * 75.0
                self.assertTrue(any(
                    math.isclose(point.y, expected_y)
                    for point in first.segments_by_uav[index][lane_id].points
                ))
                early_y.append(expected_y)
            self.assertEqual(len(set(early_y)), 4)
            edges = [lower] + sorted(early_y) + [lower + 600.0]
            maximum_distance = max(
                edges[1] - edges[0],
                edges[-1] - edges[-2],
                max((right - left) * 0.5
                    for left, right in zip(edges[1:-2], edges[2:-1])),
            )
            self.assertLessEqual(maximum_distance, 112.5)

        expected_lengths = {
            0: 22969.804392711434,
            1: 22630.50285577908,
            2: 22212.895133493694,
        }
        for index, length in route_length_by_uav(first).items():
            self.assertAlmostEqual(length, expected_lengths[index], places=6)


class FleetDispatchCoreTest(unittest.TestCase):
    def test_mission_budget_configuration_is_fail_closed(self):
        plan = build_p2_full_coverage_plan()
        for mission_limit, reserve in (
            (0.0, 300.0),
            (2100.0, 0.0),
            (2100.0, 2100.0),
            (2100.0, 2200.0),
            (float("nan"), 300.0),
        ):
            with self.subTest(mission_limit=mission_limit, reserve=reserve):
                with self.assertRaises(ValueError):
                    FleetDispatchCore(
                        plan,
                        AUTHORIZATION_TOKEN,
                        mission_time_limit_sec=mission_limit,
                        landing_reserve_sec=reserve,
                    )

    def test_search_budget_returns_with_five_minute_landing_reserve(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        before = core.enforce_mission_budget(1799.9)
        self.assertEqual(before.actions, ())
        self.assertEqual(core.snapshot().phase, "ACTIVE")

        cutoff = core.enforce_mission_budget(1800.0)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertFalse(core.snapshot().failure_latched)
        self.assertIn("preserving 300.0s", cutoff.reason)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in cutoff.actions],
            [(0, "RETURN"), (1, "RETURN"), (2, "RETURN")],
        )

    def test_backwards_mission_clock_latches_coordinated_return(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        self.assertEqual(core.enforce_mission_budget(10.0).actions, ())
        backwards = core.enforce_mission_budget(9.0)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertTrue(core.snapshot().failure_latched)
        self.assertTrue(all(item.directive == "RETURN" for item in backwards.actions))

    def test_release_timeout_must_fit_strictly_inside_start_transaction(self):
        validate_release_start_timeouts(8.0, 55.0)
        for release_timeout, start_timeout in (
            (55.0, 55.0),
            (56.0, 55.0),
            (float("nan"), 55.0),
            (8.0, float("inf")),
            (0.0, 55.0),
            (True, 55.0),
            (8.0, False),
        ):
            with self.subTest(
                release_timeout=release_timeout,
                start_timeout=start_timeout,
            ), self.assertRaises(ValueError):
                validate_release_start_timeouts(release_timeout, start_timeout)

    def test_status_rejects_invalid_preflight_contract_fields(self):
        for updates in (
            {"preflight_ready": 1},
            {"preflight_stable_sec": -0.001},
            {"preflight_stable_sec": float("nan")},
            {"preflight_stable_sec": float("inf")},
        ):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                status(0, 0.0, **updates)

    def test_begin_requires_ready_and_full_stability_window(self):
        for updates, fragment in (
            ({"preflight_ready": False}, "preflight is not ready"),
            ({"preflight_stable_sec": 3.999}, "stable duration"),
        ):
            with self.subTest(updates=updates):
                plan = build_p2_full_coverage_plan()
                core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
                for index in range(3):
                    core.observe(
                        status(index, 0.0, **(updates if index == 1 else {}))
                    )
                result = core.begin(0.0)
                self.assertFalse(result.accepted)
                self.assertIn(fragment, result.reason)
                self.assertEqual(result.actions, ())
                self.assertEqual(core.snapshot().phase, "WAITING_READY")

        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
        for index in range(3):
            core.observe(status(index, 0.0, preflight_stable_sec=4.0))
        accepted = core.begin(0.0)
        self.assertTrue(accepted.accepted)
        self.assertEqual([action.kind for action in accepted.actions], ["STAGE"] * 3)

    def test_commit_and_initial_release_recheck_preflight_contract(self):
        for barrier in ("commit", "release"):
            with self.subTest(barrier=barrier):
                plan, core = ready_core()
                staged = core.begin(0.0)
                for action in staged.actions:
                    core.record_stage_result(
                        action.uav_index, True, plan.plan_hash, "", 0.0
                    )
                if barrier == "release":
                    committed = core.begin_commit(0.0)
                    for action in committed.actions:
                        core.record_commit_result(
                            action.uav_index, True, plan.plan_hash, "", 0.0
                        )
                for index in range(3):
                    core.observe(
                        status(
                            index,
                            0.1,
                            preflight_ready=index != 2,
                            preflight_stable_sec=4.1 if index != 2 else 0.0,
                        )
                    )
                result = (
                    core.begin_commit(0.1)
                    if barrier == "commit"
                    else core.start_release(0.1)
                )
                self.assertFalse(result.accepted)
                self.assertIn("preflight is not ready", result.reason)
                self.assertEqual(core.snapshot().phase, "FAILED_GROUNDED")
                self.assertTrue(
                    all(action.directive == "CANCEL_GROUNDED" for action in result.actions)
                )

    def test_release_gate_ignores_preflight_fields_after_airborne(self):
        plan, core = ready_core()
        staged = core.begin(0.0)
        for action in staged.actions:
            core.record_stage_result(
                action.uav_index, True, plan.plan_hash, "", 0.0
            )
        committed = core.begin_commit(0.0)
        for action in committed.actions:
            core.record_commit_result(
                action.uav_index, True, plan.plan_hash, "", 0.0
            )
        first = core.start_release(0.0)
        core.record_release_result(1, True, "", 0.0)
        for index in range(3):
            core.observe(
                status(
                    index,
                    0.1,
                    mission_state="TRANSIT" if index == 1 else "WAIT_READY",
                    armed=index == 1,
                    landed=index != 1,
                    origin_clear=index == 1,
                    preflight_ready=index != 1,
                    preflight_stable_sec=0.0 if index == 1 else 4.1,
                )
            )
        second = core.tick(0.1)
        self.assertEqual(
            [(action.kind, action.uav_index) for action in second.actions],
            [("RELEASE", 0)],
        )

    def test_missing_authorization_never_emits_an_action(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(plan, "")
        for index in range(3):
            core.observe(status(index, 0.0))
        begin = core.begin(0.0)
        tick = core.tick(0.1)
        returned = core.force_return(0.2, "operator")
        self.assertFalse(begin.accepted)
        self.assertEqual(begin.actions, ())
        self.assertEqual(tick.actions, ())
        self.assertEqual(returned.actions, ())
        self.assertEqual(core.snapshot().phase, "DISABLED")

    def test_preflight_requires_all_three_complete_health_signals(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
        core.observe(status(0, 0.0))
        core.observe(status(1, 0.0, perception_ready=False))
        core.observe(status(2, 0.0))
        result = core.begin(0.0)
        self.assertFalse(result.accepted)
        self.assertIn("readiness", result.reason)
        self.assertEqual(result.actions, ())
        snapshot = core.snapshot()
        self.assertEqual(snapshot.phase, "PREARM_HOLD")
        self.assertEqual(snapshot.operational_phase, "WAITING_READY")
        self.assertTrue(snapshot.prearm_hold_active)
        self.assertEqual(snapshot.prearm_hold_outcome, "ACTIVE")
        self.assertEqual(snapshot.prearm_hold_uav_indices, (1,))
        self.assertEqual(snapshot.prearm_hold_started_at, 0.0)
        self.assertEqual(snapshot.prearm_hold_deadline, 15.0)
        self.assertFalse(snapshot.failure_latched)

    def test_prearm_perception_hold_recovers_before_exact_deadline(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(
            plan,
            AUTHORIZATION_TOKEN,
            status_timeout_sec=10.0,
            prearm_perception_hold_sec=8.0,
        )
        for index in range(3):
            core.observe(status(index, 0.0, perception_ready=index != 0))
        self.assertFalse(core.begin(0.0).accepted)

        for index in range(3):
            core.observe(status(index, 7.999))
        recovered = core.begin(7.999)
        self.assertTrue(recovered.accepted)
        self.assertTrue(all(action.kind == "STAGE" for action in recovered.actions))
        snapshot = core.snapshot()
        self.assertEqual(snapshot.phase, "STAGING")
        self.assertEqual(snapshot.prearm_hold_outcome, "RECOVERED")
        self.assertEqual(snapshot.prearm_hold_last_observed_at, 7.999)
        self.assertFalse(snapshot.failure_latched)

    def test_prearm_perception_hold_times_out_at_exact_monotonic_deadline(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(
            plan,
            AUTHORIZATION_TOKEN,
            status_timeout_sec=10.0,
            prearm_perception_hold_sec=8.0,
        )
        for index in range(3):
            core.observe(status(index, 0.0, perception_ready=index != 2))
        self.assertFalse(core.begin(0.0).accepted)
        for index in range(3):
            core.observe(status(index, 8.0, perception_ready=index != 2))
        timeout = core.begin(8.0)
        self.assertFalse(timeout.accepted)
        self.assertEqual(
            [(action.uav_index, action.directive) for action in timeout.actions],
            [(0, "CANCEL_GROUNDED"), (1, "CANCEL_GROUNDED"), (2, "CANCEL_GROUNDED")],
        )
        snapshot = core.snapshot()
        self.assertEqual(snapshot.phase, "FAILED_GROUNDED")
        self.assertTrue(snapshot.failure_latched)
        self.assertFalse(snapshot.prearm_hold_active)
        self.assertEqual(snapshot.prearm_hold_outcome, "TIMED_OUT")
        self.assertEqual(snapshot.prearm_hold_deadline, 8.0)

    def test_recovery_at_exact_prearm_deadline_is_still_a_timeout(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(
            plan,
            AUTHORIZATION_TOKEN,
            status_timeout_sec=10.0,
            prearm_perception_hold_sec=8.0,
        )
        for index in range(3):
            core.observe(status(index, 0.0, perception_ready=index != 0))
        self.assertFalse(core.begin(0.0).accepted)
        for index in range(3):
            core.observe(status(index, 8.0, perception_ready=True))

        timeout = core.begin(8.0)
        self.assertFalse(timeout.accepted)
        self.assertEqual(core.snapshot().phase, "FAILED_GROUNDED")
        self.assertEqual(core.snapshot().prearm_hold_outcome, "TIMED_OUT")
        self.assertTrue(
            all(action.directive == "CANCEL_GROUNDED" for action in timeout.actions)
        )

    def test_waiting_ready_tick_timeout_cancels_a_grounded_fleet(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(
            plan,
            AUTHORIZATION_TOKEN,
            status_timeout_sec=10.0,
            prearm_perception_hold_sec=8.0,
        )
        for index in range(3):
            core.observe(status(index, 0.0, perception_ready=index != 1))
        self.assertFalse(core.begin(0.0).accepted)
        for index in range(3):
            core.observe(status(index, 8.0, perception_ready=index != 1))

        timeout = core.tick(8.0)
        self.assertFalse(timeout.accepted)
        self.assertEqual(core.snapshot().phase, "FAILED_GROUNDED")
        self.assertEqual(
            [action.directive for action in timeout.actions],
            ["CANCEL_GROUNDED", "CANCEL_GROUNDED", "CANCEL_GROUNDED"],
        )

    def test_hard_or_airborne_transition_during_ground_hold_returns_all(self):
        for update in (
            {"healthy": False, "failure_reason": "watchdog tripped"},
            {"armed": True, "landed": False},
        ):
            plan = build_p2_full_coverage_plan()
            core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
            for index in range(3):
                core.observe(status(index, 0.0, perception_ready=index != 1))
            self.assertFalse(core.begin(0.0).accepted)
            for index in range(3):
                values = {"perception_ready": index != 1}
                if index == 1:
                    values.update(update)
                core.observe(status(index, 0.1, **values))
            failed = core.tick(0.1)
            self.assertEqual(core.snapshot().phase, "RETURNING")
            self.assertTrue(core.snapshot().failure_latched)
            self.assertEqual(core.snapshot().prearm_hold_outcome, "HARD_FAILURE")
            self.assertEqual(
                [(action.uav_index, action.directive) for action in failed.actions],
                [(0, "RETURN"), (1, "RETURN"), (2, "RETURN")],
            )

    def test_aggregate_unhealthy_never_masquerades_as_perception_only(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
        core.observe(status(0, 0.0))
        core.observe(
            status(
                1,
                0.0,
                healthy=False,
                perception_ready=False,
                failure_reason="hard health was not independently asserted",
            )
        )
        core.observe(status(2, 0.0))
        result = core.begin(0.0)
        self.assertFalse(result.accepted)
        self.assertIn("hard unhealthy", result.reason)
        self.assertEqual(result.actions, ())
        self.assertEqual(core.snapshot().phase, "WAITING_READY")
        self.assertEqual(core.snapshot().prearm_hold_outcome, "NONE")

    def test_changing_dropout_uav_does_not_extend_first_deadline(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(
            plan,
            AUTHORIZATION_TOKEN,
            status_timeout_sec=10.0,
            prearm_perception_hold_sec=8.0,
        )
        for index in range(3):
            core.observe(status(index, 0.0, perception_ready=index != 0))
        self.assertFalse(core.begin(0.0).accepted)
        for index in range(3):
            core.observe(status(index, 4.0, perception_ready=index != 2))
        held = core.begin(4.0)
        self.assertFalse(held.accepted)
        self.assertEqual(core.snapshot().prearm_hold_uav_indices, (2,))
        self.assertEqual(core.snapshot().prearm_hold_deadline, 8.0)
        for index in range(3):
            core.observe(status(index, 8.0, perception_ready=index != 2))
        timeout = core.begin(8.0)
        self.assertFalse(timeout.accepted)
        self.assertTrue(core.snapshot().failure_latched)
        self.assertEqual(core.snapshot().prearm_hold_outcome, "TIMED_OUT")

    def test_release_gate_holds_grounded_uav_without_releasing_next(self):
        plan, core = ready_core()
        begin = core.begin(0.0)
        for action in begin.actions:
            core.record_stage_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        commit = core.begin_commit(0.0)
        for action in commit.actions:
            core.record_commit_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        first = core.start_release(0.0)
        core.record_release_result(first.actions[0].uav_index, True, "", 0.0)
        core.observe(
            status(
                1,
                0.1,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
            )
        )
        core.observe(status(0, 0.1, mission_state="PREARM_HOLD", perception_ready=False))
        core.observe(status(2, 0.1, mission_state="WAIT_READY"))

        held = core.tick(0.1)
        self.assertEqual(held.actions, ())
        snapshot = core.snapshot()
        self.assertEqual(snapshot.phase, "PREARM_HOLD")
        self.assertEqual(snapshot.operational_phase, "RELEASING")
        self.assertEqual(snapshot.prearm_hold_uav_indices, (0,))
        self.assertFalse(snapshot.failure_latched)

        core.observe(
            status(
                1,
                0.2,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
            )
        )
        core.observe(status(0, 0.2, mission_state="PRESTREAM"))
        core.observe(status(2, 0.2, mission_state="WAIT_READY"))
        released = core.tick(0.2)
        self.assertEqual(
            [(action.kind, action.uav_index) for action in released.actions],
            [("RELEASE", 0)],
        )
        self.assertEqual(core.snapshot().prearm_hold_outcome, "RECOVERED")

    def test_sequential_release_soft_holds_preflight_dropout_then_recovers(self):
        for dropout in (
            {"preflight_ready": False, "preflight_stable_sec": 0.0},
            {"preflight_ready": True, "preflight_stable_sec": 3.999},
        ):
            with self.subTest(dropout=dropout):
                _, core = core_after_first_release()
                core.observe(
                    status(
                        1,
                        0.1,
                        mission_state="PRESTREAM",
                        origin_clear=True,
                        preflight_ready=False,
                        preflight_stable_sec=0.0,
                    )
                )
                core.observe(status(0, 0.1, mission_state="WAIT_READY", **dropout))
                core.observe(status(2, 0.1, mission_state="WAIT_READY"))

                held = core.tick(0.1)
                self.assertTrue(held.accepted)
                self.assertEqual(held.actions, ())
                snapshot = core.snapshot()
                self.assertEqual(snapshot.phase, "PREARM_HOLD")
                self.assertEqual(snapshot.operational_phase, "RELEASING")
                self.assertEqual(snapshot.prearm_hold_uav_indices, (0,))
                self.assertAlmostEqual(snapshot.prearm_hold_deadline, 15.1)
                self.assertFalse(snapshot.failure_latched)

                # The released vehicle remains grounded in PRESTREAM and may
                # clear its pre-arm-only fields.  The unreleased vehicle must
                # independently recover the full readiness and stability
                # contract before the next RELEASE can be emitted.
                core.observe(
                    status(
                        1,
                        0.2,
                        mission_state="PRESTREAM",
                        origin_clear=True,
                        preflight_ready=False,
                        preflight_stable_sec=0.0,
                    )
                )
                core.observe(status(0, 0.2, mission_state="WAIT_READY"))
                core.observe(status(2, 0.2, mission_state="WAIT_READY"))
                released = core.tick(0.2)
                self.assertEqual(
                    [(action.kind, action.uav_index) for action in released.actions],
                    [("RELEASE", 0)],
                )
                self.assertEqual(core.snapshot().prearm_hold_outcome, "RECOVERED")

    def test_sequential_readiness_hold_deadline_does_not_follow_uav_or_reason(self):
        _, core = core_after_first_release()
        core.observe(
            status(
                1,
                0.1,
                mission_state="PRESTREAM",
                origin_clear=True,
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        core.observe(
            status(
                0,
                0.1,
                mission_state="WAIT_READY",
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        core.observe(status(2, 0.1, mission_state="WAIT_READY"))
        self.assertEqual(core.tick(0.1).actions, ())
        self.assertAlmostEqual(core.snapshot().prearm_hold_deadline, 15.1)

        # At t=4 the affected UAV and cause change.  The original monotonic
        # deadline remains authoritative.
        core.observe(
            status(
                1,
                4.0,
                mission_state="PRESTREAM",
                origin_clear=True,
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        core.observe(status(0, 4.0, mission_state="WAIT_READY"))
        core.observe(
            status(
                2,
                4.0,
                mission_state="WAIT_READY",
                preflight_ready=True,
                preflight_stable_sec=3.999,
            )
        )
        self.assertEqual(core.tick(4.0).actions, ())
        self.assertEqual(core.snapshot().prearm_hold_uav_indices, (2,))
        self.assertAlmostEqual(core.snapshot().prearm_hold_deadline, 15.1)

        # Recovery at the exact deadline is intentionally too late.  Since a
        # RELEASE was already accepted, failure must fan out RETURN, never a
        # grounded cancellation.
        core.observe(
            status(
                1,
                15.1,
                mission_state="PRESTREAM",
                origin_clear=True,
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        core.observe(status(0, 15.1, mission_state="WAIT_READY"))
        core.observe(status(2, 15.1, mission_state="WAIT_READY"))
        timed_out = core.tick(15.1)
        self.assertTrue(timed_out.accepted)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertEqual(core.snapshot().prearm_hold_outcome, "TIMED_OUT")
        self.assertEqual(
            [(action.uav_index, action.directive) for action in timed_out.actions],
            [(0, "RETURN"), (1, "RETURN"), (2, "RETURN")],
        )

    def test_unreleased_aircraft_motion_bypasses_readiness_hold(self):
        for flight_state in (
            {"armed": True, "landed": True},
            {"armed": False, "landed": False},
        ):
            with self.subTest(flight_state=flight_state):
                _, core = core_after_first_release()
                core.observe(
                    status(
                        1,
                        0.1,
                        mission_state="TRANSIT",
                        armed=True,
                        landed=False,
                        origin_clear=True,
                    )
                )
                core.observe(
                    status(
                        0,
                        0.1,
                        mission_state="WAIT_READY",
                        preflight_ready=False,
                        preflight_stable_sec=0.0,
                        **flight_state
                    )
                )
                core.observe(status(2, 0.1, mission_state="WAIT_READY"))
                failed = core.tick(0.1)
                self.assertTrue(failed.accepted)
                self.assertEqual(core.snapshot().phase, "RETURNING")
                self.assertFalse(core.snapshot().prearm_hold_active)
                self.assertTrue(core.snapshot().failure_latched)
                self.assertIn("before RELEASE authorization", failed.reason)
                self.assertTrue(
                    all(action.directive == "RETURN" for action in failed.actions)
                )

    def test_hard_health_during_sequential_readiness_hold_returns_immediately(self):
        _, core = core_after_first_release()
        core.observe(
            status(
                1,
                0.1,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
            )
        )
        core.observe(
            status(
                0,
                0.1,
                mission_state="WAIT_READY",
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        core.observe(status(2, 0.1, mission_state="WAIT_READY"))
        self.assertEqual(core.tick(0.1).actions, ())

        core.observe(
            status(
                1,
                0.2,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
            )
        )
        core.observe(
            status(
                0,
                0.2,
                mission_state="WAIT_READY",
                healthy=False,
                preflight_ready=False,
                preflight_stable_sec=0.0,
                failure_reason="watchdog tripped",
            )
        )
        core.observe(status(2, 0.2, mission_state="WAIT_READY"))
        failed = core.tick(0.2)
        self.assertTrue(failed.accepted)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertEqual(core.snapshot().prearm_hold_outcome, "HARD_FAILURE")
        self.assertTrue(all(action.directive == "RETURN" for action in failed.actions))

    def test_critical_collision_preempts_sequential_readiness_hold(self):
        _, core = core_after_two_releases()
        core.observe(
            status(
                0,
                0.2,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
                position_x=0.0,
                position_z=30.0,
            )
        )
        core.observe(
            status(
                1,
                0.2,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                origin_clear=True,
                position_x=10.0,
                position_z=31.0,
            )
        )
        core.observe(
            status(
                2,
                0.2,
                mission_state="WAIT_READY",
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )

        failed = core.tick(0.2)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertEqual(core.snapshot().prearm_hold_outcome, "HARD_FAILURE")
        self.assertIn("critical fleet separation breach", failed.reason)
        self.assertEqual(
            [(action.uav_index, action.directive) for action in failed.actions],
            [(0, "RETURN"), (1, "RETURN"), (2, "RETURN")],
        )

    def test_sequential_release_uses_its_longer_ground_settling_bound(self):
        _, core = core_after_two_releases(
            status_timeout_sec=70.0,
            prearm_perception_hold_sec=30.0,
            sequential_release_prearm_hold_sec=60.0,
        )
        for index in (0, 1):
            core.observe(
                status(
                    index,
                    0.2,
                    mission_state="TRANSIT",
                    armed=True,
                    landed=False,
                    origin_clear=True,
                )
            )
        core.observe(
            status(
                2,
                0.2,
                mission_state="WAIT_READY",
                preflight_ready=False,
                preflight_stable_sec=0.0,
            )
        )
        held = core.tick(0.2)
        self.assertEqual(held.actions, ())
        self.assertEqual(core.snapshot().prearm_hold_deadline, 60.2)

        # The original 30-second startup bound must not abort a healthy,
        # disarmed vehicle which is merely settling after another takeoff.
        for index in (0, 1):
            core.observe(
                status(
                    index,
                    30.2,
                    mission_state="TRANSIT",
                    armed=True,
                    landed=False,
                    origin_clear=True,
                )
            )
        core.observe(
            status(
                2,
                30.2,
                mission_state="WAIT_READY",
                preflight_ready=True,
                preflight_stable_sec=4.0,
            )
        )
        released = core.tick(30.2)
        self.assertEqual(
            [(action.kind, action.uav_index) for action in released.actions],
            [("RELEASE", 2)],
        )
        self.assertEqual(core.snapshot().prearm_hold_outcome, "RECOVERED")

    def test_collision_hold_remains_release_barrier_until_resume_tick(self):
        _, core = core_after_two_releases()

        def observe_separation(now, distance, third_ready):
            core.observe(
                status(
                    0,
                    now,
                    mission_state="TRANSIT",
                    armed=True,
                    landed=False,
                    origin_clear=True,
                    position_x=0.0,
                    position_z=30.0,
                )
            )
            core.observe(
                status(
                    1,
                    now,
                    mission_state="TRANSIT",
                    armed=True,
                    landed=False,
                    origin_clear=True,
                    position_x=distance,
                    position_z=31.0,
                )
            )
            core.observe(
                status(
                    2,
                    now,
                    mission_state="WAIT_READY",
                    preflight_ready=third_ready,
                    preflight_stable_sec=4.0 if third_ready else 0.0,
                )
            )

        # Readiness is held while a 20 m pair independently demands a collision
        # HOLD. The safety directive wins; no RELEASE is mixed into the tick.
        observe_separation(0.2, 20.0, False)
        caution = core.tick(0.2)
        self.assertEqual(
            [(action.kind, action.uav_index, action.directive)
             for action in caution.actions],
            [("DIRECTIVE", 1, "HOLD")],
        )
        self.assertFalse(any(action.kind == "RELEASE" for action in caution.actions))
        core.record_directive_result(caution.actions[0], True, 0.2)

        # While both barriers remain active, the persistent collision HOLD
        # must not hide the readiness hold's exact deadline evidence.
        observe_separation(0.25, 20.0, False)
        doubly_held = core.tick(0.25)
        self.assertEqual(doubly_held.actions, ())
        self.assertIn("deadline=15.200000", doubly_held.reason)
        self.assertIn("collision HOLD remains active", doubly_held.reason)
        self.assertTrue(core.snapshot().prearm_hold_active)

        # Readiness recovers, but a persistent <30 m separation does not emit a
        # duplicate HOLD and must still prevent the pending third RELEASE.
        observe_separation(0.3, 20.0, True)
        persistent = core.tick(0.3)
        self.assertEqual(persistent.actions, ())
        self.assertEqual(core.snapshot().prearm_hold_outcome, "RECOVERED")
        self.assertEqual(core.snapshot().operational_phase, "RELEASING")

        # The existing collision hold remains authoritative throughout the
        # 30--50 m warning band.
        observe_separation(0.4, 40.0, True)
        warning = core.tick(0.4)
        self.assertEqual(warning.actions, ())
        self.assertEqual(core.snapshot().operational_phase, "RELEASING")

        # Crossing 50 m emits RESUME only. RELEASE is deferred to the next tick
        # so the two directive transactions can never be coalesced.
        observe_separation(0.5, 60.0, True)
        resumed = core.tick(0.5)
        self.assertEqual(
            [(action.kind, action.uav_index, action.directive)
             for action in resumed.actions],
            [("DIRECTIVE", 1, "RESUME")],
        )
        core.record_directive_result(resumed.actions[0], True, 0.5)

        observe_separation(0.6, 60.0, True)
        released = core.tick(0.6)
        self.assertEqual(
            [(action.kind, action.uav_index) for action in released.actions],
            [("RELEASE", 2)],
        )

    def test_airborne_perception_loss_never_enters_prearm_hold(self):
        plan, core = ready_core()
        begin = core.begin(0.0)
        for action in begin.actions:
            core.record_stage_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        commit = core.begin_commit(0.0)
        for action in commit.actions:
            core.record_commit_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        first = core.start_release(0.0)
        core.record_release_result(1, True, "", 0.0)
        core.observe(
            status(
                1,
                0.1,
                mission_state="TRANSIT",
                armed=True,
                landed=False,
                perception_ready=False,
            )
        )
        core.observe(status(0, 0.1, mission_state="WAIT_READY"))
        core.observe(status(2, 0.1, mission_state="WAIT_READY"))
        failed = core.tick(0.1)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertFalse(core.snapshot().prearm_hold_active)
        self.assertTrue(core.snapshot().failure_latched)
        self.assertTrue(all(action.directive == "RETURN" for action in failed.actions))

    def test_preflight_rejects_a_future_status_timestamp(self):
        plan = build_p2_full_coverage_plan()
        core = FleetDispatchCore(plan, AUTHORIZATION_TOKEN)
        core.observe(status(0, 0.0))
        core.observe(status(1, 0.1))
        core.observe(status(2, 0.0))
        result = core.begin(0.0)
        self.assertFalse(result.accepted)
        self.assertIn("future", result.reason)
        self.assertEqual(result.actions, ())

    def test_stage_hash_mismatch_cancels_every_grounded_vehicle(self):
        plan, core = ready_core()
        actions = core.begin(0.0).actions
        self.assertEqual([action.kind for action in actions], ["STAGE"] * 3)
        outcome = core.record_stage_result(0, True, "wrong", "", 0.0)
        self.assertFalse(outcome.accepted)
        self.assertTrue(core.snapshot().failure_latched)
        self.assertEqual(core.snapshot().phase, "FAILED_GROUNDED")
        self.assertEqual(
            [(action.uav_index, action.directive) for action in outcome.actions],
            [(0, "CANCEL_GROUNDED"), (1, "CANCEL_GROUNDED"), (2, "CANCEL_GROUNDED")],
        )

    def test_commit_barrier_rechecks_status_freshness(self):
        plan, core = ready_core()
        transition = core.begin(0.0)
        for action in transition.actions:
            core.record_stage_result(
                action.uav_index, True, plan.plan_hash, "staged", 3.0
            )
        outcome = core.begin_commit(3.0)
        self.assertFalse(outcome.accepted)
        self.assertIn("stale", outcome.reason)
        self.assertEqual(core.snapshot().phase, "FAILED_GROUNDED")
        self.assertTrue(all(item.directive == "CANCEL_GROUNDED" for item in outcome.actions))

    def test_two_phase_barrier_and_takeoff_release_order(self):
        plan, core = ready_core()
        transition = core.begin(0.0)
        for action in transition.actions:
            core.record_stage_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        self.assertEqual(core.snapshot().phase, "STAGED")
        transition = core.begin_commit(0.0)
        self.assertEqual([action.kind for action in transition.actions], ["COMMIT"] * 3)
        for action in transition.actions:
            core.record_commit_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        self.assertEqual(core.snapshot().phase, "COMMITTED")

        first = core.start_release(0.0)
        self.assertEqual([item.uav_index for item in first.actions], [1])
        core.record_release_result(1, True, "", 0.0)
        self.assertEqual(core.tick(0.1).actions, ())

        for index in range(3):
            core.observe(
                status(
                    index,
                    0.2,
                    armed=index == 1,
                    landed=index != 1,
                    origin_clear=index == 1,
                )
            )
        second = core.tick(0.2)
        self.assertEqual([item.uav_index for item in second.actions], [0])
        core.record_release_result(0, True, "", 0.2)
        for index in range(3):
            core.observe(
                status(
                    index,
                    0.3,
                    armed=index != 2,
                    landed=index == 2,
                    origin_clear=index in (0, 1),
                )
            )
        third = core.tick(0.3)
        self.assertEqual([item.uav_index for item in third.actions], [2])
        core.record_release_result(2, True, "", 0.3)
        self.assertEqual(core.snapshot().phase, "ACTIVE")

    def test_any_active_fault_returns_all_and_never_reassigns(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.observe(
            status(
                2,
                1.2,
                armed=True,
                landed=False,
                healthy=False,
                failure_reason="perception lost",
            )
        )
        result = core.tick(1.2)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertTrue(core.snapshot().failure_latched)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in result.actions],
            [(0, "RETURN"), (1, "RETURN"), (2, "RETURN")],
        )
        self.assertFalse(
            any(item.kind in ("STAGE", "COMMIT", "RELEASE") for item in result.actions)
        )

    def test_active_perception_pulse_recovers_without_return(self):
        plan, core = ready_core(active_perception_grace_sec=15.0)
        commit_and_release_all(plan, core)
        for index in (0, 1, 2):
            core.observe(
                status(
                    index,
                    2.0,
                    mission_state="MISSION",
                    armed=True,
                    landed=False,
                    perception_ready=index != 0,
                )
            )
        held = core.tick(2.0)
        self.assertEqual(core.snapshot().phase, "ACTIVE")
        self.assertEqual(held.actions, ())

        core.observe(
            status(
                0,
                3.0,
                mission_state="MISSION",
                armed=True,
                landed=False,
                perception_ready=True,
            )
        )
        recovered = core.tick(3.0)
        self.assertEqual(core.snapshot().phase, "ACTIVE")
        self.assertEqual(recovered.actions, ())

    def test_active_perception_loss_past_grace_returns_all(self):
        plan, core = ready_core(active_perception_grace_sec=15.0)
        commit_and_release_all(plan, core)
        for timestamp in (2.0, 17.0):
            for index in (0, 1, 2):
                core.observe(
                    status(
                        index,
                        timestamp,
                        mission_state="MISSION",
                        armed=True,
                        landed=False,
                        perception_ready=index != 0,
                    )
                )
            result = core.tick(timestamp)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertTrue(core.snapshot().failure_latched)
        self.assertEqual(len(result.actions), 3)

    def test_return_is_retried_until_each_adapter_acknowledges(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        first = core.force_return(1.2, "operator")
        self.assertEqual(len(first.actions), 3)
        core.observe(
            status(0, 1.3, mission_state="MISSION", armed=True, landed=False)
        )
        core.observe(
            status(1, 1.3, mission_state="RETURN_TO_HOLD", armed=True, landed=False)
        )
        core.observe(
            status(2, 1.3, mission_state="WAIT_LAND_CLEARANCE", armed=True, landed=False)
        )
        retry = core.tick(1.3)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in retry.actions],
            [(0, "RETURN")],
        )

    def test_operator_return_retry_preserves_nonfailure_terminal_semantics(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        first = core.force_return(1.2, "operator")
        self.assertEqual(len(first.actions), 3)
        self.assertFalse(core.snapshot().failure_latched)

        retry = core.retry_return(1.3, "operator retry", latch_failure=False)
        self.assertEqual(len(retry.actions), 3)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertFalse(core.snapshot().failure_latched)

        failed_retry = core.retry_return(1.4, "RPC outcome unknown")
        self.assertEqual(len(failed_retry.actions), 3)
        self.assertTrue(core.snapshot().failure_latched)

    def test_persistent_returning_perception_loss_latches_but_does_not_block_landing(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator")
        for index in range(3):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                    perception_ready=False,
                )
            )

        first = core.tick(1.3)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in first.actions],
            [(1, "LAND_CLEARANCE")],
        )
        self.assertTrue(core.snapshot().failure_latched)
        core.record_directive_result(first.actions[0], True, 1.31)

        core.observe(
            status(
                1,
                1.4,
                mission_state="COMPLETE",
                armed=False,
                landed=True,
                perception_ready=False,
            )
        )
        for index in (0, 2):
            core.observe(
                status(
                    index,
                    1.4,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                    perception_ready=False,
                )
            )
        second = core.tick(1.4)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in second.actions],
            [(0, "LAND_CLEARANCE")],
        )
        core.record_directive_result(second.actions[0], True, 1.41)

        core.observe(
            status(
                0,
                1.5,
                mission_state="COMPLETE",
                armed=False,
                landed=True,
                perception_ready=False,
            )
        )
        core.observe(
            status(
                2,
                1.5,
                mission_state="WAIT_LAND_CLEARANCE",
                armed=True,
                landed=False,
                perception_ready=False,
            )
        )
        third = core.tick(1.5)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in third.actions],
            [(2, "LAND_CLEARANCE")],
        )
        core.record_directive_result(third.actions[0], True, 1.51)
        core.observe(
            status(
                2,
                1.6,
                mission_state="COMPLETE",
                armed=False,
                landed=True,
                perception_ready=False,
            )
        )
        terminal = core.tick(1.6)
        self.assertEqual(terminal.actions, ())
        self.assertEqual(core.snapshot().phase, "COMPLETE")
        self.assertTrue(core.snapshot().failure_latched)

    def test_terminal_grounded_vehicle_ignores_late_perception_pulse(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator")
        core.observe(
            status(
                1,
                1.3,
                mission_state="COMPLETE",
                armed=False,
                landed=True,
                perception_ready=False,
            )
        )
        for index in (0, 2):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                    perception_ready=True,
                )
            )

        transition = core.tick(1.3)
        self.assertFalse(core.snapshot().failure_latched)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in transition.actions],
            [(0, "LAND_CLEARANCE")],
        )
    def test_airborne_hard_fault_blocks_clearance_until_terminal_grounded(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator")
        core.observe(
            status(
                1,
                1.3,
                mission_state="RETURNING",
                armed=True,
                landed=False,
                healthy=False,
                failure_reason="synthetic timing fault",
            )
        )
        for index in (0, 2):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                )
            )
        blocked = core.tick(1.3)
        self.assertEqual(blocked.actions, ())
        self.assertTrue(core.snapshot().failure_latched)

        core.observe(
            status(
                1,
                1.4,
                mission_state="ABORTED",
                armed=False,
                landed=True,
                healthy=False,
                failure_reason="synthetic timing fault",
            )
        )
        recovered = core.tick(1.4)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in recovered.actions],
            [(0, "LAND_CLEARANCE")],
        )

    def test_nonterminal_ground_flags_never_release_the_next_landing(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator")
        core.observe(
            status(
                1,
                1.3,
                mission_state="RETURNING",
                armed=False,
                landed=True,
            )
        )
        for index in (0, 2):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                )
            )
        result = core.tick(1.3)
        self.assertEqual(result.actions, ())
        self.assertEqual(core.snapshot().phase, "RETURNING")

    def test_failed_landing_clearance_rolls_back_and_retries(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator")
        for index in range(3):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="WAIT_LAND_CLEARANCE",
                    armed=True,
                    landed=False,
                )
            )
        first = core.tick(1.3)
        self.assertEqual(first.actions[0].directive, "LAND_CLEARANCE")
        core.record_directive_result(first.actions[0], False, 1.31)
        retried = core.tick(1.32)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in retried.actions],
            [(1, "LAND_CLEARANCE")],
        )
        core.record_directive_result(retried.actions[0], True, 1.33)
        self.assertEqual(core.tick(1.34).actions, ())
        self.assertTrue(core.snapshot().failure_latched)

    def test_terminal_labels_are_not_return_ack_without_ground_evidence(self):
        for mission_state, armed, landed, healthy in (
            ("COMPLETE", True, False, True),
            ("ABORTED", True, False, False),
            ("ABORTED", False, False, False),
        ):
            with self.subTest(
                mission_state=mission_state, armed=armed, landed=landed
            ):
                plan, core = ready_core()
                commit_and_release_all(plan, core)
                core.force_return(1.2, "operator")
                core.observe(
                    status(
                        1,
                        1.3,
                        mission_state=mission_state,
                        armed=armed,
                        landed=landed,
                        healthy=healthy,
                        failure_reason=("synthetic abort" if not healthy else ""),
                    )
                )
                for index in (0, 2):
                    core.observe(
                        status(
                            index,
                            1.3,
                            mission_state="WAIT_LAND_CLEARANCE",
                            armed=True,
                            landed=False,
                        )
                    )
                result = core.tick(1.3)
                self.assertEqual(
                    [(item.uav_index, item.directive) for item in result.actions],
                    [(1, "RETURN")],
                )
                self.assertEqual(core.snapshot().phase, "RETURNING")

    def test_return_supersedes_a_collision_hold_without_resume_loop(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.observe(
            status(0, 1.2, armed=True, landed=False, position_x=0.0)
        )
        core.observe(
            status(1, 1.2, armed=True, landed=False, position_x=20.0)
        )
        core.observe(
            status(2, 1.2, armed=True, landed=False, position_x=200.0)
        )
        held = core.tick(1.2)
        self.assertEqual(held.actions[0].directive, "HOLD")
        core.record_directive_result(held.actions[0], True, 1.21)
        core.force_return(1.22, "operator")
        for index in range(3):
            core.observe(
                status(
                    index,
                    1.3,
                    mission_state="RETURN_TO_HOLD",
                    armed=True,
                    landed=False,
                    position_x=float(index * 100),
                )
            )
        result = core.tick(1.3)
        self.assertEqual(result.actions, ())
        self.assertEqual(core.snapshot().phase, "RETURNING")

    def test_collision_hold_resume_and_critical_return(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.observe(
            status(
                0,
                1.2,
                armed=True,
                landed=False,
                position_x=0.0,
                position_z=26.0,
            )
        )
        core.observe(
            status(
                1,
                1.2,
                armed=True,
                landed=False,
                position_x=20.0,
                position_z=30.0,
            )
        )
        core.observe(status(2, 1.2, armed=True, landed=False, position_x=200.0))
        vertically_separated = core.tick(1.2)
        self.assertEqual(vertically_separated.actions, ())

        core.observe(status(0, 1.3, armed=True, landed=False, position_x=0.0))
        core.observe(status(1, 1.3, armed=True, landed=False, position_x=20.0))
        held = core.tick(1.3)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in held.actions],
            [(1, "HOLD")],
        )
        core.record_directive_result(held.actions[0], True, 1.31)

        core.observe(status(0, 1.4, armed=True, landed=False, position_x=0.0))
        core.observe(status(1, 1.4, armed=True, landed=False, position_x=40.0))
        still_held = core.tick(1.4)
        self.assertEqual(still_held.actions, ())

        core.observe(status(0, 1.5, armed=True, landed=False, position_x=0.0))
        core.observe(status(1, 1.5, armed=True, landed=False, position_x=60.0))
        core.observe(status(2, 1.5, armed=True, landed=False, position_x=200.0))
        resumed = core.tick(1.5)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in resumed.actions],
            [(1, "RESUME")],
        )

        core.observe(status(0, 1.6, armed=True, landed=False, position_x=0.0))
        core.observe(status(1, 1.6, armed=True, landed=False, position_x=10.0))
        critical = core.tick(1.6)
        self.assertTrue(core.snapshot().failure_latched)
        self.assertTrue(all(item.directive == "RETURN" for item in critical.actions))

    def test_normal_completion_uses_sequential_landing_clearance(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        for index in range(3):
            core.observe(
                status(index, 1.2, mission_state="ROUTE_COMPLETE", armed=True, landed=False)
            )
        returning = core.tick(1.2)
        self.assertFalse(core.snapshot().failure_latched)
        self.assertTrue(all(item.directive == "RETURN" for item in returning.actions))

        for index in range(3):
            core.observe(
                status(index, 1.3, mission_state="WAIT_LAND_CLEARANCE", armed=True, landed=False)
            )
        first = core.tick(1.3)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in first.actions],
            [(1, "LAND_CLEARANCE")],
        )
        core.observe(status(1, 1.4, mission_state="COMPLETE", armed=False, landed=True))
        second = core.tick(1.4)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in second.actions],
            [(0, "LAND_CLEARANCE")],
        )
        core.observe(status(0, 1.5, mission_state="COMPLETE", armed=False, landed=True))
        third = core.tick(1.5)
        self.assertEqual(
            [(item.uav_index, item.directive) for item in third.actions],
            [(2, "LAND_CLEARANCE")],
        )
        core.observe(status(2, 1.6, mission_state="COMPLETE", armed=False, landed=True))
        complete = core.tick(1.6)
        self.assertEqual(complete.actions, ())
        self.assertEqual(core.snapshot().phase, "COMPLETE")

    def test_return_never_completes_on_a_pending_arm_transaction(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "synthetic return during ARM acknowledgement")
        core.observe(
            status(
                0,
                1.3,
                mission_state="ARM_ACK_HOLD",
                armed=False,
                landed=True,
            )
        )
        core.observe(status(1, 1.3, mission_state="COMPLETE", armed=False, landed=True))
        core.observe(status(2, 1.3, mission_state="COMPLETE", armed=False, landed=True))

        pending = core.tick(1.3)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertEqual(
            [(action.uav_index, action.directive) for action in pending.actions],
            [(0, "RETURN")],
        )

        core.observe(status(0, 1.4, mission_state="ABORTED", armed=False, landed=True))
        terminal = core.tick(1.4)
        self.assertEqual(terminal.actions, ())
        self.assertEqual(core.snapshot().phase, "COMPLETE")
        self.assertTrue(core.snapshot().failure_latched)

    def test_unknown_release_cannot_complete_from_wait_ready(self):
        plan, core = ready_core()
        transition = core.begin(0.0)
        for action in transition.actions:
            core.record_stage_result(
                action.uav_index, True, plan.plan_hash, "staged", 0.0
            )
        transition = core.begin_commit(0.0)
        for action in transition.actions:
            core.record_commit_result(
                action.uav_index, True, plan.plan_hash, "committed", 0.0
            )
        release = core.start_release(0.0)
        self.assertEqual(release.actions[0].uav_index, 1)
        failed = core.record_release_result(
            1, False, "transaction outcome is unknown", 0.0
        )
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertTrue(all(action.directive == "RETURN" for action in failed.actions))

        for index in range(3):
            core.observe(
                status(index, 0.1, mission_state="WAIT_READY", armed=False, landed=True)
            )
        unresolved = core.tick(0.1)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertEqual(
            [(action.uav_index, action.directive) for action in unresolved.actions],
            [(1, "RETURN")],
        )

        core.observe(status(1, 0.2, mission_state="ABORTED", armed=False, landed=True))
        core.observe(status(0, 0.2, mission_state="WAIT_READY", armed=False, landed=True))
        core.observe(status(2, 0.2, mission_state="WAIT_READY", armed=False, landed=True))
        terminal = core.tick(0.2)
        self.assertEqual(terminal.actions, ())
        self.assertEqual(core.snapshot().phase, "COMPLETE")

    def test_return_terminal_ground_evidence_must_be_fresh(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "test stale terminal evidence")
        for index in range(3):
            core.observe(status(index, 1.3, mission_state="COMPLETE", armed=False, landed=True))
        stale = core.tick(4.0)
        self.assertTrue(all(action.directive == "RETURN" for action in stale.actions))
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertTrue(core.snapshot().failure_latched)

    def test_returning_fault_cannot_be_reported_as_clean_completion(self):
        plan, core = ready_core()
        commit_and_release_all(plan, core)
        core.force_return(1.2, "operator return")
        core.observe(
            status(
                0,
                1.3,
                mission_state="ABORTED",
                armed=False,
                landed=True,
                healthy=False,
                failure_reason="synthetic hard failure during return",
            )
        )
        core.observe(status(1, 1.3, mission_state="COMPLETE", armed=False, landed=True))
        core.observe(status(2, 1.3, mission_state="COMPLETE", armed=False, landed=True))

        terminal = core.tick(1.3)
        self.assertEqual(terminal.actions, ())
        snapshot = core.snapshot()
        self.assertEqual(snapshot.phase, "COMPLETE")
        self.assertTrue(snapshot.failure_latched)
        self.assertIn("synthetic hard failure", snapshot.reason)

    def test_stale_status_during_release_forces_return(self):
        plan, core = ready_core()
        begin = core.begin(0.0)
        for action in begin.actions:
            core.record_stage_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        commit = core.begin_commit(0.0)
        for action in commit.actions:
            core.record_commit_result(action.uav_index, True, plan.plan_hash, "", 0.0)
        first = core.start_release(0.0)
        core.record_release_result(first.actions[0].uav_index, True, "", 0.0)
        result = core.tick(2.51)
        self.assertEqual(core.snapshot().phase, "RETURNING")
        self.assertIn("stale", result.reason)


if __name__ == "__main__":
    unittest.main()
