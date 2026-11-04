#!/usr/bin/env python3

import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


LAUNCH = Path(__file__).resolve().parents[1] / "launch" / "remote_runtime_three_uav.launch"


class RemoteLaunchContractTest(unittest.TestCase):
    def test_development_image_gate_reaches_remote_node(self):
        root = ET.parse(str(LAUNCH)).getroot()
        public = {item.attrib["name"]: item.attrib.get("default", "")
                  for item in root.findall("arg")}
        self.assertEqual(public["publish_debug_image"], "false")
        self.assertEqual(public["debug_authorization"], "")

        node = root.find("group/node")
        self.assertIsNotNone(node)
        params = {item.attrib["name"]: item.attrib["value"]
                  for item in node.findall("param")}
        self.assertEqual(
            params["publish_debug_image"], "$(arg publish_debug_image)")
        self.assertEqual(
            params["debug_authorization"], "$(arg debug_authorization)")


if __name__ == "__main__":
    unittest.main()
