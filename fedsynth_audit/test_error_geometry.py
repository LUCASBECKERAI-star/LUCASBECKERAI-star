"""Tiny artificial SOFTWARE TEST fixtures only, never patient study evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import inspect_error_origin as eo
import native_geometry_audit as ga

try:
    import nibabel as nib
    import SimpleITK as sitk
    NIFTI_RUNTIME = True
except ImportError:
    NIFTI_RUNTIME = False


class ConnectivityTests(unittest.TestCase):
    def test_components_use_entire_cube_not_only_mask(self):
        ct = np.zeros((5, 5, 5), np.float32)
        ct[0:3, 2, 2] = -900
        ct[3, 3, 3] = -400
        mask = np.zeros_like(ct)
        mask[2, 2, 2] = mask[3, 3, 3] = 1
        rows, checks = eo.partition_error("SOFTWARE_TEST", "A", np.ones_like(ct), ct, mask,
                                          np.stack([ct + 10] * 3))
        groups = {r["group"]: r for r in rows}
        self.assertEqual(groups["ct_lt_minus200_border_connected_6"]["n_voxels"], 1)
        self.assertEqual(groups["ct_lt_minus200_not_border_connected_6"]["n_voxels"], 1)
        self.assertEqual(groups["full_original_support"]["n_voxels"], 2)
        self.assertAlmostEqual(groups["ct_lt_minus200_border_connected_6"]["absolute_error_contribution_to_full_mae_hu"], 5)
        self.assertEqual(checks["low_components_whole_cube"], 2)
        self.assertTrue(checks["mae_contribution_sum_matches"])

    def test_diagonal_low_voxels_are_not_six_connected(self):
        ct = np.zeros((3, 3, 3), np.float32)
        ct[0, 0, 0] = ct[1, 1, 1] = -500
        border, nonborder, metadata = eo.low_connectivity(ct)
        self.assertTrue(border[0, 0, 0])
        self.assertTrue(nonborder[1, 1, 1])
        self.assertEqual(metadata["low_components_whole_cube"], 2)

    def test_disjoint_intensity_boundaries_and_weighted_error(self):
        ct = np.array([-201, -200, 199, 200, 499, 500], np.float32).reshape(1, 2, 3)
        pred = ct + np.arange(6, dtype=np.float32).reshape(ct.shape)
        rows, checks = eo.partition_error("SOFTWARE_TEST", "A", np.ones_like(ct), ct,
                                          np.ones_like(ct), np.stack([pred] * 3))
        groups = {r["group"]: r for r in rows}
        self.assertEqual(groups["ct_minus200_to_lt200"]["n_voxels"], 2)
        self.assertEqual(groups["ct_200_to_lt500"]["n_voxels"], 2)
        self.assertEqual(groups["ct_ge500"]["n_voxels"], 1)
        self.assertAlmostEqual(sum(r["absolute_error_contribution_to_full_mae_hu"] for r in rows[1:]), 2.5)
        self.assertTrue(checks["weighted_bias_matches"])

    def test_nonfinite_ct_outside_mask_still_blocks_connectivity(self):
        ct = np.zeros((3, 3, 3), np.float32)
        ct[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "throughout"):
            eo.low_connectivity(ct)

    def test_zero_error_and_empty_groups_do_not_divide_by_zero(self):
        ct = np.zeros((2, 2, 2), np.float32)
        rows, checks = eo.partition_error("SOFTWARE_TEST", "A", np.ones_like(ct), ct,
                                          np.ones_like(ct), np.stack([ct] * 3))
        self.assertEqual(rows[0]["mae_hu"], 0)
        self.assertTrue(all(np.isnan(r["fraction_total_absolute_error"]) for r in rows))
        self.assertTrue(checks["mae_contribution_sum_matches"])

    def test_manifest_reports_a_failed_case_without_hiding_it(self):
        with tempfile.TemporaryDirectory(prefix="SOFTWARE_TEST_ONLY_") as d:
            root = Path(d)
            ct = np.zeros((2, 2, 2), np.float32)
            np.savez(root / "good.npz", ct=ct, mr=ct, mask=np.ones_like(ct), plane0=ct, plane1=ct, plane2=ct)
            from regionalqa.regional_qa import EXPECTED_SYNTHESIS_MODEL_SHA256
            (root / "manifest.json").write_text(json.dumps({
                "case_id": "SOFTWARE_TEST_1", "center": "A", "status": "complete_trace_no_parity_claim",
                "model_sha256": EXPECTED_SYNTHESIS_MODEL_SHA256,
                "case_npz": {"path": "good.npz", "sha256": eo.sha256(root / "good.npz")},
                "fixture_only": True}))
            pd.DataFrame([{"case_id": "SOFTWARE_TEST_1", "center": "A", "npz_path": "good.npz"},
                          {"case_id": "SOFTWARE_TEST_2", "center": "B", "npz_path": "missing.npz"}]).to_csv(root / "cases.csv", index=False)
            report = eo.run(root / "cases.csv", root / "out")
            self.assertEqual(report["status"], "INCOMPLETE_FAILED_CASES")
            self.assertEqual(report["n_expected"], 2)
            self.assertEqual(report["n_success"], 1)
            self.assertEqual(len(pd.read_csv(root / "out" / "case_status.csv")), 2)


class GeometryCoreTests(unittest.TestCase):
    def setUp(self):
        self.g = {"size_xyz": [3, 4, 5], "spacing_xyz_mm": [2, 3, 4],
                  "origin_lps_mm": [10, 20, 30], "direction_lps": np.eye(3).ravel().tolist()}

    def test_lps_ras_conversion(self):
        expected = np.array([[-2, 0, 0, -10], [0, -3, 0, -20], [0, 0, 4, 30], [0, 0, 0, 1]])
        np.testing.assert_allclose(ga.affine_ras_from_itk(self.g), expected)

    def test_grid_check_has_no_hidden_relative_tolerance_or_registration_claim(self):
        a = copy.deepcopy(self.g)
        a["origin_lps_mm"][0] = 10000
        b = copy.deepcopy(a)
        b["origin_lps_mm"][0] += .0001
        self.assertFalse(ga.compare_grids(a, b)["grid_metadata_equal"])
        self.assertFalse(ga.compare_grids(a, a)["registration_proven"])

    def test_crop_loss_uses_original_support_and_reports_fractional_weight_separately(self):
        mask = np.ones((5, 5, 5), np.float32)
        mask[1:4, 1:4, 1:4] = .25
        before = mask.copy()
        result = ga.crop_mask_loss(mask, (1, 1, 1), (3, 3, 3))
        self.assertEqual(result["mask_support_before"], 125)
        self.assertEqual(result["mask_support_retained"], 27)
        self.assertAlmostEqual(result["crop_dropped_mask_fraction"], 98 / 125)
        self.assertAlmostEqual(result["crop_dropped_mask_weight_fraction"], 98 / 104.75)
        np.testing.assert_array_equal(mask, before)
        with self.assertRaises(ValueError):
            ga.crop_mask_loss(mask, (3, 3, 3), (3, 3, 3))


@unittest.skipUnless(NIFTI_RUNTIME, "Actual NIfTI header software tests require SimpleITK and nibabel")
class NiftiHeaderTests(unittest.TestCase):
    def make_image(self, path, conflict=False, units="mm"):
        affine = np.diag([1., 2., 3., 1.])
        affine[:3, 3] = [10., 20., 30.]
        image = nib.Nifti1Image(np.ones((3, 4, 5), np.float32), affine)
        image.header.set_xyzt_units(units)
        image.set_qform(affine, code=1)
        alternative = affine.copy()
        if conflict:
            alternative[0, 3] += 10
        image.set_sform(alternative, code=1)
        nib.save(image, str(path))

    def test_actual_header_coordinate_conversion_and_qform_sform_match(self):
        with tempfile.TemporaryDirectory(prefix="SOFTWARE_TEST_ONLY_") as d:
            path = Path(d) / "fixture.nii.gz"
            self.make_image(path)
            facts = ga.image_facts(path)
            self.assertEqual(facts["geometry"]["size_xyz"], [3, 4, 5])
            self.assertFalse(facts["nifti_header"]["qform_sform_conflict"])
            self.assertTrue(facts["nifti_header"]["nibabel_selected_vs_itk_ras_affine_equal"])

    def test_header_conflict_is_flagged_and_unknown_units_not_assumed(self):
        with tempfile.TemporaryDirectory(prefix="SOFTWARE_TEST_ONLY_") as d:
            p = Path(d) / "conflict.nii.gz"
            self.make_image(p, conflict=True)
            self.assertTrue(ga.image_facts(p)["nifti_header"]["qform_sform_conflict"])
            q = Path(d) / "unknown.nii.gz"
            self.make_image(q, units="unknown")
            facts = ga.image_facts(q)["nifti_header"]
            self.assertEqual(facts["itk_comparison"], "not_computed_unknown_spatial_units")
            self.assertNotIn("nibabel_selected_vs_itk_ras_affine_equal", facts)

    def test_full_manifest_metadata_audit_does_not_change_source(self):
        with tempfile.TemporaryDirectory(prefix="SOFTWARE_TEST_ONLY_") as d:
            root = Path(d)
            row = {"case_id": "SOFTWARE_TEST_ONLY", "center": "A"}
            hashes = {}
            for name in ("mr", "ct", "mask"):
                path = root / (name + ".nii.gz")
                self.make_image(path)
                row[name + "_path"] = path.name
                hashes[name] = ga.sha256(path)
            pd.DataFrame([row]).to_csv(root / "native.csv", index=False)
            report = ga.run(root / "native.csv", root / "out")
            self.assertEqual(report["n_audited"], 1)
            self.assertEqual(report["status"], "COMPLETE_METADATA_AUDIT")
            for name in hashes:
                self.assertEqual(hashes[name], ga.sha256(root / (name + ".nii.gz")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
