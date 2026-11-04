import ast
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET


class FleetControlStaticTest(unittest.TestCase):
    def setUp(self):
        self.package = Path(__file__).resolve().parents[1]

    def test_control_launch_is_separate_and_disabled_by_default(self):
        fleet = self.package / "launch/fleet_control.launch"
        public = self.package / "launch/three_uav_control.launch"
        for path in (fleet, public):
            root = ET.fromstring(path.read_text(encoding="utf-8"))
            authorization = [
                item for item in root.findall("arg") if item.get("name") == "fleet_authorization"
            ]
            self.assertEqual(len(authorization), 1)
            self.assertEqual(authorization[0].get("default"), "")
            include_targets = [item.get("file", "").lower() for item in root.findall("include")]
            self.assertFalse(any("shadow" in target for target in include_targets))

    def test_ros_adapter_has_no_direct_vehicle_or_score_interface(self):
        source = (self.package / "scripts/fleet_control_node.py").read_text(encoding="utf-8")
        forbidden = (
            "/cmd_pose_enu",
            "/cmd_vel_flu",
            "/mavros/setpoint",
            "/mavros/cmd",
            "/gazebo/model_states",
            "/zhihang2026/static_targets/pose",
            "/zhihang2026/dynamic_targets/pose",
            "custom_msgs",
        )
        for fragment in forbidden:
            self.assertNotIn(fragment, source)
        self.assertIn("if not self.core.authorized", source)
        self.assertIn("ServiceProxy", source)

    def test_checked_in_configuration_cannot_authorize_dispatch(self):
        config = (self.package / "config/fleet_control.yaml").read_text(encoding="utf-8")
        self.assertIn('fleet_authorization: ""', config)
        self.assertNotIn("DISPATCH_STANDARD_VTOL_FLEET_012", config)

    @staticmethod
    def _numeric_assignment(source, name):
        tree = ast.parse(source)
        for statement in tree.body:
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
                continue
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id == name:
                return float(ast.literal_eval(statement.value))
        raise AssertionError("missing numeric assignment {}".format(name))

    @staticmethod
    def _yaml_number(source, name):
        match = re.search(
            r"^{}:\s*([0-9]+(?:\.[0-9]+)?)\s*$".format(re.escape(name)),
            source,
            re.MULTILINE,
        )
        if match is None:
            raise AssertionError("missing YAML scalar {}".format(name))
        return float(match.group(1))

    def test_checked_in_timeout_nesting_matches_runner_outer_bound(self):
        config = (self.package / "config/fleet_control.yaml").read_text(
            encoding="utf-8"
        )
        node_source = (self.package / "scripts/fleet_control_node.py").read_text(
            encoding="utf-8"
        )
        runner_source = (
            self.package.parents[1] / "scripts/run_three_uav_p2_campaign.py"
        ).read_text(encoding="utf-8")
        service_timeout = self._yaml_number(config, "service_timeout_sec")
        status_timeout = self._yaml_number(config, "status_timeout_sec")
        release_timeout = self._yaml_number(
            config, "release_service_timeout_sec"
        )
        start_timeout = self._yaml_number(
            config, "start_transaction_timeout_sec"
        )
        prearm_hold_timeout = self._yaml_number(
            config, "prearm_perception_hold_sec"
        )
        sequential_hold_timeout = self._yaml_number(
            config, "sequential_release_prearm_hold_sec"
        )
        runner_timeout = self._numeric_assignment(
            runner_source, "FLEET_START_RPC_TIMEOUT_SEC"
        )
        progress_age_timeout = self._numeric_assignment(
            runner_source, "FLEET_PROGRESS_MAX_AGE_SEC"
        )

        self.assertEqual(service_timeout, 2.0)
        self.assertEqual(status_timeout, 60.0)
        self.assertEqual(release_timeout, 8.0)
        self.assertEqual(start_timeout, 115.0)
        self.assertEqual(prearm_hold_timeout, 30.0)
        self.assertEqual(sequential_hold_timeout, 60.0)
        self.assertEqual(runner_timeout, 120.0)
        self.assertEqual(progress_age_timeout, 60.0)
        self.assertLess(service_timeout, release_timeout)
        self.assertLess(release_timeout, start_timeout)
        self.assertLess(start_timeout, runner_timeout)
        self.assertLess(start_timeout + service_timeout + 0.25, runner_timeout)
        self.assertEqual(
            self._numeric_assignment(
                node_source, "_RELEASE_SERVICE_TIMEOUT_HARD_MAX_SEC"
            ),
            10.0,
        )
        self.assertEqual(
            self._numeric_assignment(
                node_source, "_RELEASE_SERVICE_TIMEOUT_DEFAULT_SEC"
            ),
            8.0,
        )
        self.assertEqual(
            self._numeric_assignment(
                node_source, "_START_TRANSACTION_TIMEOUT_DEFAULT_SEC"
            ),
            115.0,
        )
        self.assertEqual(
            self._numeric_assignment(
                node_source, "_START_TRANSACTION_TIMEOUT_HARD_MAX_SEC"
            ),
            120.0,
        )

    def test_only_release_uses_the_longer_rpc_budget(self):
        source = (self.package / "scripts/fleet_control_node.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(source)
        methods = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods[node.name] = node

        def timeout_attribute(method_name):
            calls = [
                node
                for node in ast.walk(methods[method_name])
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_wait_and_call"
            ]
            self.assertEqual(len(calls), 1, method_name)
            timeout_keywords = [
                item.value for item in calls[0].keywords if item.arg == "timeout_sec"
            ]
            self.assertEqual(len(timeout_keywords), 1, method_name)
            value = timeout_keywords[0]
            self.assertIsInstance(value, ast.Attribute)
            self.assertIsInstance(value.value, ast.Name)
            self.assertEqual(value.value.id, "self")
            return value.attr

        self.assertEqual(
            timeout_attribute("_call_release"), "release_service_timeout_sec"
        )
        for method_name in ("_call_stage", "_call_commit", "_call_directive"):
            self.assertEqual(timeout_attribute(method_name), "service_timeout_sec")

        def release_cancellable_keyword(method_name):
            calls = [
                node
                for node in ast.walk(methods[method_name])
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_wait_and_call"
            ]
            self.assertEqual(len(calls), 1, method_name)
            return [
                item.value
                for item in calls[0].keywords
                if item.arg == "release_cancellable"
            ]

        release_cancel = release_cancellable_keyword("_call_release")
        self.assertEqual(len(release_cancel), 1)
        self.assertIsInstance(release_cancel[0], ast.Constant)
        self.assertIs(release_cancel[0].value, True)
        for method_name in ("_call_stage", "_call_commit", "_call_directive"):
            self.assertEqual(release_cancellable_keyword(method_name), [])

        execute_release = methods["_execute_release"]
        linearized_commit = False
        for context in ast.walk(execute_release):
            if not isinstance(context, ast.With):
                continue
            holds_cancel_lock = any(
                isinstance(item.context_expr, ast.Attribute)
                and isinstance(item.context_expr.value, ast.Name)
                and item.context_expr.value.id == "self"
                and item.context_expr.attr == "start_state_lock"
                for item in context.items
            )
            commits_result = any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "record_release_result"
                for statement in context.body
                for node in ast.walk(statement)
            )
            linearized_commit = linearized_commit or (
                holds_cancel_lock and commits_result
            )
        self.assertTrue(
            linearized_commit,
            "release cancellation check and core result commit must share the latch lock",
        )

        calls_by_line = sorted(
            (node.lineno, node.func.attr)
            for node in ast.walk(execute_release)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr
            in (
                "record_release_result",
                "_execute_directives_concurrently",
                "_check_start_transaction",
            )
        )
        record_line = next(
            line for line, name in calls_by_line if name == "record_release_result"
        )
        safety_fanout_line = next(
            line
            for line, name in calls_by_line
            if name == "_execute_directives_concurrently" and line > record_line
        )
        post_commit_cancel_line = next(
            line
            for line, name in calls_by_line
            if name == "_check_start_transaction" and line > record_line
        )
        self.assertLess(
            safety_fanout_line,
            post_commit_cancel_line,
            "a start cancellation must not discard RETURN actions from a RELEASE result",
        )


if __name__ == "__main__":
    unittest.main()
