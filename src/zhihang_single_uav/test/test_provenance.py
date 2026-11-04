from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from zhihang_single_uav.provenance import build_run_manifest, sha256_file


class ProvenanceTest(unittest.TestCase):
    def test_hash_and_manifest_are_deterministic_and_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "config.yaml"
            source.write_text("safe: true\n", encoding="utf-8")
            self.assertEqual(len(sha256_file(source)), 64)
            with patch("zhihang_single_uav.provenance.git_snapshot", return_value={
                "commit": "a" * 40, "branch": "main", "dirty": False, "status": [],
            }), patch(
                "zhihang_single_uav.provenance._command",
                return_value="test-version",
            ) as command:
                manifest = build_run_manifest(
                    run_id="run", uav_id=0, workspace=root,
                    effective_parameters={"rate": 15},
                    provenance_files={"config": source},
                )
            self.assertEqual(manifest["schema_version"], 2)
            self.assertFalse(manifest["git"]["dirty"])
            self.assertEqual(manifest["file_sha256"]["config"]["sha256"], sha256_file(source))
            self.assertEqual(
                command.call_args_list,
                [
                    call(("rosversion", "-d")),
                    call(("pkg-config", "--modversion", "gazebo")),
                ],
            )

    def test_missing_file_fails_closed(self):
        with self.assertRaises(FileNotFoundError):
            sha256_file("/definitely/missing/zhihang-file")


if __name__ == "__main__":
    unittest.main()
