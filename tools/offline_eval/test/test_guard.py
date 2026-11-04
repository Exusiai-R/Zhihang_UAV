import json
from pathlib import Path
import tempfile
import time
import unittest

from zhihang_offline_eval.guard import EvidenceError, sha256_file, validate_evidence


class EvidenceGuardTest(unittest.TestCase):
    def test_token_and_hash_are_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            team = root / "team.bag"
            truth = root / "truth.bag"
            team.write_bytes(b"team")
            truth.write_bytes(b"truth")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 2,
                "evidence_sha256": {
                    "team_bag": sha256_file(team),
                    "truth_bag": sha256_file(truth),
                },
            }))
            old = time.time() - 10
            for path in (team, truth, manifest):
                path.touch()
                import os
                os.utime(path, (old, old))
            with self.assertRaises(EvidenceError):
                validate_evidence(team, truth, manifest, "WRONG")
            loaded, hashes = validate_evidence(team, truth, manifest, "EVALUATE_BAG_ONLY")
            self.assertEqual(loaded["schema_version"], 2)
            self.assertEqual(hashes["team_bag"], sha256_file(team))


if __name__ == "__main__":
    unittest.main()
