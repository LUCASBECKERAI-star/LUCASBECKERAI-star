"""Identity-gate tests on tiny artificial software fixtures, never patient data."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from regional_qa import EXPECTED_SYNTHESIS_MODEL_SHA256, sha256, verify_case_source


class OriginalManifestIdentityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="SOFTWARE_FIXTURE_ONLY_")
        self.root = Path(self.tmp.name)
        self.npz = self.root / "case_modelspace.npz"
        np.savez(self.npz, fixture=np.ones((2, 2, 2), dtype=np.float32))
        self.manifest = self.root / "manifest.json"
        self.metadata = {"case_id": "SOFTWARE_CASE_A", "center": "A",
                         "status": "complete_trace_no_parity_claim", "fixture_only": True,
                         "model_sha256": EXPECTED_SYNTHESIS_MODEL_SHA256,
                         "case_npz": {"path": self.npz.name, "sha256": sha256(self.npz),
                                      "bytes": self.npz.stat().st_size}}
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        self.manifest.write_text(json.dumps(self.metadata))

    def check(self):
        return verify_case_source("SOFTWARE_CASE_A", "A", self.npz)

    def test_completed_matching_identity_passes(self):
        self.assertTrue(self.check()["identity_verified_before_array_loading"])

    def test_swapped_patient_or_center_is_rejected(self):
        for field, wrong in (("case_id", "SOFTWARE_CASE_B"), ("center", "B")):
            original = self.metadata[field]
            self.metadata[field] = wrong
            self.save()
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                self.check()
            self.metadata[field] = original

    def test_changed_npz_bytes_are_rejected(self):
        np.savez(self.npz, fixture=np.zeros((2, 2, 2), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "bytes differ"):
            self.check()

    def test_renamed_npz_with_same_bytes_is_rejected(self):
        second = self.root / "wrong_case.npz"
        second.write_bytes(self.npz.read_bytes())
        with self.assertRaisesRegex(ValueError, "path differs"):
            verify_case_source("SOFTWARE_CASE_A", "A", second, self.manifest)

    def test_incomplete_or_wrong_checkpoint_rejected(self):
        for field, wrong in (("status", "incomplete"), ("model_sha256", "0" * 64)):
            original = self.metadata[field]
            self.metadata[field] = wrong
            self.save()
            with self.assertRaises(ValueError):
                self.check()
            self.metadata[field] = original

    def test_missing_original_manifest_rejected(self):
        self.manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            self.check()


if __name__ == "__main__":
    unittest.main(verbosity=2)
