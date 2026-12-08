"""Synthetic arrays ONLY test software invariants; no patient/research results."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from scipy import ndimage
from stress_conditions import condition_arrays, input_difference
from compare_stages import REQUIRED, compare, difference
from audit_common import Recorder
from run_stress import metrics, paired_contrasts


class StressSoftwareTests(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(0.1, 0.9, 8**3, dtype=np.float32).reshape(8, 8, 8)
        self.mask = np.zeros_like(self.x)
        self.mask[2:6, 2:6, 2:6] = 1
        self.mask[1, 2:6, 2:6] = 0.3
        self.arms = {name: a for name, a, _ in condition_arrays(self.x, self.mask, "SOFTWARE_TEST")}

    def test_baseline_and_source_are_unchanged(self):
        np.testing.assert_array_equal(self.arms["baseline"], self.x)
        np.testing.assert_array_equal(self.x, np.linspace(0.1, 0.9, 8**3, dtype=np.float32).reshape(8, 8, 8))

    def test_background_control_changes_only_background(self):
        inside = self.mask != 0
        np.testing.assert_array_equal(self.arms["background_zero"][inside], self.x[inside])
        self.assertTrue(np.all(self.arms["background_zero"][~inside] == 0))
        self.assertGreater(np.count_nonzero(self.arms["background_zero"] != self.x), 0)

    def test_legacy_blur_exactly_reproduced(self):
        a = ndimage.gaussian_filter(self.x, sigma=1, mode="nearest").astype(np.float32)
        a[self.mask == 0] = 0
        np.testing.assert_array_equal(a, self.arms["blur_filter_then_zero"])

    def test_legacy_downup_exactly_reproduced(self):
        a = ndimage.zoom(self.x, (0.5,)*3, order=1, mode="nearest", prefilter=False)
        a = ndimage.zoom(a, (2,)*3, order=1, mode="nearest", prefilter=False).astype(np.float32)
        a[self.mask == 0] = 0
        np.testing.assert_array_equal(a, self.arms["downup_filter_then_zero"])

    def test_filters_have_identical_inside_for_background_controls(self):
        inside = self.mask != 0
        for label in ("blur", "downup"):
            f = self.arms[f"{label}_filter_only"]
            for suffix in ("filter_then_zero", "filter_restore_background"):
                np.testing.assert_array_equal(f[inside], self.arms[f"{label}_{suffix}"][inside])
            np.testing.assert_array_equal(self.x[~inside], self.arms[f"{label}_filter_restore_background"][~inside])

    def test_noise_deterministic_without_background_change(self):
        again = {name: a for name, a, _ in condition_arrays(self.x, self.mask, "SOFTWARE_TEST")}
        for sigma in ("0.03", "0.06"):
            np.testing.assert_array_equal(self.arms[f"noise_{sigma}"], again[f"noise_{sigma}"])
            np.testing.assert_array_equal(self.x[self.mask == 0], again[f"noise_{sigma}"][self.mask == 0])

    def test_fractional_mask_included(self):
        a = self.arms["background_zero"]
        np.testing.assert_array_equal(a[self.mask == 0.3], self.x[self.mask == 0.3])

    def test_odd_shapes_fail_instead_of_cropping_silently(self):
        with self.assertRaises(ValueError):
            list(condition_arrays(np.ones((7, 8, 8)), np.ones((7, 8, 8)), "T"))

    def test_nonfinite_data_fail(self):
        x = self.x.copy(); x[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(condition_arrays(x, self.mask, "T"))

    def test_no_aliases_and_all_float32(self):
        self.assertEqual(len(self.arms), 10)
        self.assertTrue(all(a.dtype == np.float32 for a in self.arms.values()))
        saved = self.arms["baseline"].copy()
        self.arms["noise_0.03"][0, 0, 0] = 1.0
        np.testing.assert_array_equal(saved, self.arms["baseline"])

    def test_input_delta_labelled_inside_outside(self):
        report = input_difference(self.x, self.arms["background_zero"], self.mask)
        self.assertEqual(report["inside"]["n_changed"], 0)
        self.assertGreater(report["outside"]["n_changed"], 0)


class ComparisonSoftwareTests(unittest.TestCase):
    def trace(self, path, offset=0):
        m = {"case_id": "SOFTWARE_TEST", "implementation": "synthetic_software_test_only",
             "model_sha256": "software-test-not-real-model", "inputs": {"mr": {"sha256": "m"}, "mask": {"sha256": "k"}}}
        rec = Recorder(path, m)
        for name in REQUIRED:
            rec.save(name, np.ones((4, 4, 4), dtype=np.float32) + (offset if name == "plane0" else 0))
        rec.flush("complete_trace_no_parity_claim")

    def test_equal_without_policy_never_claims_parity(self):
        with tempfile.TemporaryDirectory() as d:
            self.trace(Path(d)/"a"); self.trace(Path(d)/"b")
            r = compare(Path(d)/"a", Path(d)/"b")
            self.assertEqual(r["status"], "NOT_ADJUDICATED_NO_DECLARED_TOLERANCES")

    def test_small_known_difference_detected_by_declared_policy(self):
        with tempfile.TemporaryDirectory() as d:
            self.trace(Path(d)/"a"); self.trace(Path(d)/"b", 0.125)
            policy = {"declared_at": "SOFTWARE_TEST_ONLY", "rationale": "Invariant test", "stages": {s: {"atol": 0, "rtol": 0} for s in REQUIRED}}
            r = compare(Path(d)/"a", Path(d)/"b", policy)
            self.assertEqual(r["comparisons"]["plane0"]["all_voxels"]["max_abs_difference"], 0.125)
            self.assertEqual(r["status"], "DIFFERENCE_OR_MISSING_STAGE_REQUIRES_INVESTIGATION")

    def test_hash_tampering_fails(self):
        with tempfile.TemporaryDirectory() as d:
            self.trace(Path(d)/"a"); self.trace(Path(d)/"b")
            p = Path(d)/"b/plane0.npy"
            p.write_bytes(p.read_bytes()+b"tamper")
            with self.assertRaises(ValueError):
                compare(Path(d)/"a", Path(d)/"b")

    def test_different_input_hashes_fail(self):
        with tempfile.TemporaryDirectory() as d:
            self.trace(Path(d)/"a"); self.trace(Path(d)/"b")
            p = Path(d)/"b/manifest.json"
            m = json.loads(p.read_text()); m["inputs"]["mask"]["sha256"] = "different"
            p.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                compare(Path(d)/"a", Path(d)/"b")

    def test_disjoint_intensity_boundaries(self):
        ct = np.array([-201, -200, 199, 200, 499, 500], dtype=np.float32).reshape(1, 1, 6)
        pred, score, mask = ct + 2, np.ones_like(ct), np.ones_like(ct)
        r = metrics(ct, pred, score, mask)
        self.assertEqual(r["low_ct_lt_minus200_n"], 1)
        self.assertEqual(r["soft_minus200_to_lt200_n"], 2)
        self.assertEqual(r["bone_200_to_lt500_n"], 2)
        self.assertEqual(r["dense_ge500_n"], 1)
        self.assertEqual(r["bone_ge200_n"], 3)
        self.assertEqual(r["full_mae_hu"], 2)

    def test_factorial_interaction_arithmetic(self):
        rows = [{"case_id": "SOFTWARE_TEST", "center": "X", "condition": cond,
                 "full_mae_hu": value, "p95_range_hu": value}
                for cond, value in [("baseline", 10), ("background_zero", 12), ("blur_filter_only", 15),
                                    ("blur_filter_then_zero", 20), ("blur_filter_restore_background", 14)]]
        result = {r["contrast"]: r for r in paired_contrasts(rows)}
        self.assertEqual(result["blur_historical_mixed_background_contrast"]["delta_full_mae_hu"], 3)
        self.assertEqual(result["blur_filter_zero_interaction_fixed_background_levels"]["delta_full_mae_hu"], 4)
        self.assertEqual(result["blur_zero_vs_original_background_with_filter"]["delta_full_mae_hu"], 6)
        self.assertEqual(result["blur_outside_filtering_with_inside_fixed"]["delta_full_mae_hu"], 1)
        self.assertEqual(result["blur_added_zero_after_filter"]["delta_full_mae_hu"], 5)

    def test_nonfinite_prediction_cannot_silently_remove_evaluation_voxels(self):
        ct = np.ones((2, 2, 2), dtype=np.float32)
        for field in ("ct", "prediction", "range", "mask"):
            data = {key: ct.copy() for key in ("ct", "prediction", "range", "mask")}
            data[field][0, 0, 0] = np.nan
            with self.assertRaises(ValueError):
                metrics(data["ct"], data["prediction"], data["range"], data["mask"])

    def test_mismatched_evaluation_shapes_rejected(self):
        ct = np.ones((2, 2, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            metrics(ct, ct, ct, ct[:1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
