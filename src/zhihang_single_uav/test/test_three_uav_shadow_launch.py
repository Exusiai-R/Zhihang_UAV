#!/usr/bin/env python3

from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_ROOT = PACKAGE_ROOT / "launch"


def include_args(include: ET.Element) -> dict:
    return {arg.attrib["name"]: arg.attrib.get("value", "") for arg in include.findall("arg")}


class ThreeUavShadowLaunchTest(unittest.TestCase):
    def test_instance_has_immutable_shadow_gates(self) -> None:
        root = ET.parse(str(LAUNCH_ROOT / "uav_shadow_instance.launch")).getroot()
        includes = root.findall("include")
        self.assertEqual(len(includes), 2)

        by_file = {Path(item.attrib["file"]).name: include_args(item) for item in includes}
        self.assertEqual(
            by_file["safety_watchdog.launch"]["enable_watchdog"], "false"
        )
        self.assertEqual(
            by_file["safety_watchdog.launch"]["watchdog_authorization"], ""
        )
        self.assertEqual(by_file["single_uav.launch"]["enable_control"], "false")
        self.assertEqual(by_file["single_uav.launch"]["allow_arm"], "false")
        self.assertEqual(by_file["single_uav.launch"]["control_authorization"], "")

        # These gates are constants, not public launch arguments that can be
        # overridden accidentally from three_uav_shadow.launch.
        public_args = {item.attrib["name"] for item in root.findall("arg")}
        self.assertTrue(
            {
                "enable_control",
                "allow_arm",
                "control_authorization",
                "enable_watchdog",
                "watchdog_authorization",
            }.isdisjoint(public_args)
        )

    def test_three_instances_are_exact_and_unique(self) -> None:
        root = ET.parse(str(LAUNCH_ROOT / "three_uav_shadow.launch")).getroot()
        includes = root.findall("include")
        self.assertEqual(len(includes), 3)
        self.assertTrue(
            all(Path(item.attrib["file"]).name == "uav_shadow_instance.launch" for item in includes)
        )

        actual = [include_args(item) for item in includes]
        for uav_id, values in enumerate(actual):
            suffix = str(uav_id)
            self.assertEqual(values["uav_id"], suffix)
            self.assertEqual(values["team_ns"], "/team/uav" + suffix)
            self.assertEqual(values["vehicle_ns"], "/standard_vtol_" + suffix)
            self.assertEqual(values["command_ns"], "/xtdrone/standard_vtol_" + suffix)
            self.assertEqual(values["mission_node_name"], "zhihang_uav" + suffix + "_mission")
            self.assertEqual(
                values["watchdog_node_name"],
                "zhihang_uav" + suffix + "_safety_watchdog",
            )
            self.assertEqual(
                values["probe_node_name"],
                "zhihang_uav" + suffix + "_interface_probe",
            )

        unique_keys = (
            "team_ns",
            "vehicle_ns",
            "command_ns",
            "mission_node_name",
            "watchdog_node_name",
            "probe_node_name",
        )
        for key in unique_keys:
            self.assertEqual(len({values[key] for values in actual}), 3, key)

    def test_launches_have_no_truth_or_scoring_interface(self) -> None:
        forbidden = (
            "/gazebo/model_states",
            "custom_msgs",
            "/score",
            "/scoring",
            "/static_targets",
            "/dynamic_targets",
        )
        for name in ("uav_shadow_instance.launch", "three_uav_shadow.launch"):
            text = (LAUNCH_ROOT / name).read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, text, name + ": " + token)

    def test_integrated_single_system_defaults_closed_and_requires_pipeline(self) -> None:
        root = ET.parse(str(LAUNCH_ROOT / "single_uav_system.launch")).getroot()
        public = {item.attrib["name"]: item.attrib.get("default") for item in root.findall("arg")}
        self.assertEqual(public["enable_control"], "false")
        self.assertEqual(public["allow_arm"], "false")
        self.assertEqual(public["control_authorization"], "")
        self.assertEqual(public["enable_watchdog"], "false")
        self.assertEqual(public["watchdog_authorization"], "")

        includes = {
            Path(item.attrib["file"]).name: include_args(item)
            for item in root.findall("include")
        }
        mission = includes["single_uav.launch"]
        self.assertEqual(mission["require_pipeline_health"], "true")
        self.assertEqual(
            mission["pipeline_ready_topic"],
            "/team/perception/uav0/pipeline_ready",
        )

        text = (LAUNCH_ROOT / "single_uav_system.launch").read_text(encoding="utf-8")
        for token in ("/gazebo/model_states", "/zhihang2026/static_targets", "/zhihang2026/dynamic_targets"):
            self.assertNotIn(token, text)


if __name__ == "__main__":
    unittest.main()
