#!/usr/bin/env python3

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_ROOT = PACKAGE_ROOT / "launch"


def _args(root):
    return {item.attrib["name"]: item.attrib.get("default") for item in root.findall("arg")}


def _include_args(include):
    return {item.attrib["name"]: item.attrib.get("value", "") for item in include.findall("arg")}


class ThreeUavSystemLaunchTest(unittest.TestCase):
    def test_control_instance_defaults_closed_and_wires_independent_gates(self):
        root = ET.parse(str(LAUNCH_ROOT / "uav_control_instance.launch")).getroot()
        public = _args(root)
        expected = {
            "enable_watchdog": "false",
            "watchdog_authorization": "",
            "enable_control": "false",
            "allow_arm": "false",
            "control_authorization": "",
            "require_clean_git_for_control": "true",
            "enable_fleet_interface": "false",
            "fleet_adapter_authorization": "",
            "enable_pipeline_health": "true",
            "require_pipeline_health": "true",
        }
        for name, default in expected.items():
            self.assertEqual(public[name], default, name)

        includes = {
            Path(item.attrib["file"]).name: _include_args(item)
            for item in root.findall("include")
        }
        self.assertEqual(
            set(includes),
            {"pipeline_health.launch", "safety_watchdog.launch", "single_uav.launch"},
        )
        watchdog = includes["safety_watchdog.launch"]
        pipeline = includes["pipeline_health.launch"]
        mission = includes["single_uav.launch"]
        self.assertEqual(
            pipeline["fusion_ready_topic"],
            "/team/fusion/uav$(arg uav_id)/ready",
        )
        self.assertEqual(watchdog["enable_watchdog"], "$(arg enable_watchdog)")
        self.assertEqual(
            watchdog["watchdog_authorization"], "$(arg watchdog_authorization)"
        )
        self.assertEqual(mission["enable_control"], "$(arg enable_control)")
        self.assertEqual(mission["allow_arm"], "$(arg allow_arm)")
        self.assertEqual(
            mission["control_authorization"], "$(arg control_authorization)"
        )
        self.assertEqual(
            mission["enable_fleet_interface"], "$(arg enable_fleet_interface)"
        )
        self.assertEqual(
            mission["fleet_adapter_authorization"],
            "$(arg fleet_adapter_authorization)",
        )
        self.assertEqual(
            mission["require_pipeline_health"], "$(arg require_pipeline_health)"
        )

    def test_three_uav_system_has_three_unique_instances_and_all_defaults_closed(self):
        path = LAUNCH_ROOT / "three_uav_system.launch"
        root = ET.parse(str(path)).getroot()
        public = _args(root)
        for name in (
            "enable_control",
            "allow_arm",
            "enable_watchdog",
            "enable_fleet_interface",
            "publish_debug_image",
            "record_dataset_images",
            "enable_official_score_publish",
        ):
            self.assertEqual(public[name], "false", name)
        self.assertEqual(public["enable_perception"], "true")
        self.assertEqual(public["enable_score_completion_fallback"], "true")
        self.assertEqual(public["require_clean_git_for_control"], "true")
        self.assertEqual(public["require_pipeline_health"], "true")
        self.assertEqual(public["perception_backend"], "local")
        self.assertEqual(public["local_execution_provider"], "cpu")
        self.assertEqual(
            public["remote_server_url"],
            "$(optenv ZH_REMOTE_INFERENCE_URL http://192.168.52.1:8765)",
        )
        for name in (
            "fleet_authorization",
            "debug_authorization",
            "dataset_authorization",
            "control_authorization_uav0",
            "control_authorization_uav1",
            "control_authorization_uav2",
            "watchdog_authorization_uav0",
            "watchdog_authorization_uav1",
            "watchdog_authorization_uav2",
            "fleet_adapter_authorization_uav0",
            "fleet_adapter_authorization_uav1",
            "fleet_adapter_authorization_uav2",
            "official_score_authorization",
            "official_score_latch_path",
        ):
            self.assertEqual(public[name], "", name)

        instances = [
            item
            for item in root.findall("include")
            if Path(item.attrib["file"]).name == "uav_control_instance.launch"
        ]
        self.assertEqual(len(instances), 3)
        for index, include in enumerate(instances):
            values = _include_args(include)
            suffix = str(index)
            self.assertEqual(values["uav_id"], suffix)
            self.assertEqual(
                values["control_authorization"],
                "$(arg control_authorization_uav{})".format(index),
            )
            self.assertEqual(
                values["require_clean_git_for_control"],
                "$(arg require_clean_git_for_control)",
            )
            self.assertEqual(
                values["watchdog_authorization"],
                "$(arg watchdog_authorization_uav{})".format(index),
            )
            self.assertEqual(
                values["fleet_adapter_authorization"],
                "$(arg fleet_adapter_authorization_uav{})".format(index),
            )
            self.assertEqual(values["enable_pipeline_health"], "$(arg enable_perception)")
            self.assertEqual(
                values["require_pipeline_health"],
                "$(arg require_pipeline_health)",
            )

        fleet = [
            item
            for item in root.findall("include")
            if Path(item.attrib["file"]).name == "fleet_control.launch"
        ]
        self.assertEqual(len(fleet), 1)
        self.assertEqual(
            _include_args(fleet[0])["fleet_authorization"],
            "$(arg fleet_authorization)",
        )
        score = [
            item
            for item in root.findall("include")
            if Path(item.attrib["file"]).name == "score_shadow.launch"
        ]
        self.assertEqual(len(score), 1)
        self.assertEqual(score[0].attrib["if"], "$(arg enable_score_adapter)")
        self.assertEqual(
            _include_args(score[0])["enable_official_publish"],
            "$(arg enable_official_score_publish)",
        )
        self.assertEqual(
            _include_args(score[0])["official_latch_path"],
            "$(arg official_score_latch_path)",
        )
        self.assertEqual(
            _include_args(score[0])["enable_completion_fallback"],
            "$(arg enable_score_completion_fallback)",
        )

        perception_group = next(
            item for item in root.findall("group")
            if item.attrib.get("if") == "$(arg enable_perception)"
        )
        detector_includes = {
            Path(item.attrib["file"]).name: item
            for item in perception_group.findall("include")
        }
        self.assertEqual(
            set(detector_includes),
            {"runtime_three_uav.launch", "remote_runtime_three_uav.launch"},
        )
        self.assertIn(
            "perception_backend') == 'local'",
            detector_includes["runtime_three_uav.launch"].attrib["if"],
        )
        self.assertEqual(
            _include_args(detector_includes["runtime_three_uav.launch"])[
                "execution_provider"],
            "$(arg local_execution_provider)",
        )
        remote = detector_includes["remote_runtime_three_uav.launch"]
        self.assertIn("perception_backend') == 'remote'", remote.attrib["if"])
        remote_args = _include_args(remote)
        self.assertEqual(remote_args["enabled"], "true")
        self.assertEqual(remote_args["server_url"], "$(arg remote_server_url)")
        self.assertEqual(
            remote_args["runtime_config"], "$(arg remote_runtime_config)"
        )
        self.assertEqual(
            remote_args["publish_debug_image"], "$(arg publish_debug_image)"
        )
        self.assertEqual(
            remote_args["debug_authorization"], "$(arg debug_authorization)"
        )

    def test_fleet_gates_are_closed_in_single_launch_and_no_truth_is_present(self):
        root = ET.parse(str(LAUNCH_ROOT / "single_uav.launch")).getroot()
        public = _args(root)
        self.assertEqual(public["enable_fleet_interface"], "false")
        self.assertEqual(public["fleet_adapter_authorization"], "")
        self.assertEqual(public["require_clean_git_for_control"], "true")
        node = root.find("node")
        params = {item.attrib["name"]: item.attrib for item in node.findall("param")}
        self.assertEqual(
            params["enable_fleet_interface"]["value"],
            "$(arg enable_fleet_interface)",
        )
        self.assertEqual(
            params["fleet_adapter_authorization"]["value"],
            "$(arg fleet_adapter_authorization)",
        )
        self.assertEqual(
            params["require_clean_git_for_control"]["value"],
            "$(arg require_clean_git_for_control)",
        )

        forbidden = (
            "/gazebo/model_states",
            "/zhihang2026/static_targets",
            "/zhihang2026/dynamic_targets",
            "ARM_STANDARD_VTOL_",
            "GUARD_STANDARD_VTOL_",
            "ADAPT_STANDARD_VTOL_",
            "DISPATCH_STANDARD_VTOL_FLEET_012",
        )
        for name in (
            "single_uav.launch",
            "uav_control_instance.launch",
            "three_uav_system.launch",
        ):
            text = (LAUNCH_ROOT / name).read_text(encoding="utf-8")
            for fragment in forbidden:
                self.assertNotIn(fragment, text, "{}: {}".format(name, fragment))


if __name__ == "__main__":
    unittest.main()
