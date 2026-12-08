"""Software unit tests only: tiny artificial arrays, never patient evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

import regional_qa as rq
import train_regional_qa as tq


def software_test_table():
    # These are deterministic software fixtures, not imaging study cases.
    ct = np.array([-1000, -300, -200, 0, 180, 200, 400, 900], dtype=np.float32).reshape(2, 2, 2)
    rows = []
    for ci, center in enumerate("ABC"):
        for i in range(3):
            delta = 10 + ci * 7 + i * 3
            planes = np.stack([ct - delta, ct + delta / 2, ct + 2 * delta])
            _, features = rq.evaluate_case(f"SOFTWARE_TEST_{center}{i}", center, np.ones_like(ct),
                                           ct, np.ones_like(ct), planes)
            rows.append(features)
    table = pd.DataFrame(rows)
    return table, table[["case_id", "center"]].copy()


class ImageAndFeatureTests(unittest.TestCase):
    def test_ct_cannot_change_runtime_features(self):
        ct = np.array([-1000, -300, -200, 0, 190, 200, 500, 900], dtype=np.float32).reshape(2, 2, 2)
        planes = np.stack([ct - 10, ct + 20, ct + 40])
        _, first = rq.evaluate_case("SOFTWARE_TEST_CT", "A", np.ones_like(ct), ct,
                                    np.ones_like(ct), planes)
        _, second = rq.evaluate_case("SOFTWARE_TEST_CT", "A", np.ones_like(ct), ct + 100,
                                     np.ones_like(ct), planes)
        np.testing.assert_allclose([first[k] for k in rq.REGIONAL_FEATURES],
                                   [second[k] for k in rq.REGIONAL_FEATURES], equal_nan=True)
        self.assertNotEqual(first["full_mae_hu"], second["full_mae_hu"])
        for group in rq.FEATURE_GROUPS.values():
            self.assertTrue(set(group).isdisjoint(rq.TARGETS))

    def test_disjoint_boundaries_include_200_only_in_bone(self):
        ct = np.array([-201, -200, 199, 200, 499, 500], dtype=np.float32).reshape(1, 2, 3)
        planes = np.stack([ct + 1, ct + 2, ct + 3])
        rows, _ = rq.evaluate_case("SOFTWARE_TEST_BOUNDARY", "A", np.ones_like(ct), ct,
                                   np.ones_like(ct), planes)
        counts = {r["region"]: r["n_voxels"] for r in rows if r["prediction"] == "median_fusion"}
        self.assertEqual(counts["ct_lt_minus200"], 1)
        self.assertEqual(counts["ct_minus200_to_lt200"], 2)
        self.assertEqual(counts["ct_200_to_lt500"], 2)
        self.assertEqual(counts["ct_ge500"], 1)
        self.assertEqual(counts["ct_bone_ge200"], 3)
        self.assertEqual(sum(counts[k] for k in ["ct_lt_minus200", "ct_minus200_to_lt200",
                                                "ct_200_to_lt500", "ct_ge500"]), counts["full_valid"])

    def test_invalid_images_and_masks_fail(self):
        good = np.ones((2, 2, 2), dtype=np.float32)
        planes = np.stack([good, good, good])
        for which in ("mr", "ct", "planes", "mask"):
            data = {"mr": good.copy(), "ct": good.copy(), "mask": good.copy(), "planes": planes.copy()}
            data[which].flat[0] = np.nan
            with self.subTest(which=which), self.assertRaises(ValueError):
                rq.validate_arrays(**data)
        for mask in (good * -1, good * 2, good * 0):
            with self.assertRaises(ValueError):
                rq.runtime_features(planes, mask)
        with self.assertRaises(ValueError):
            rq.runtime_features(planes, good[0])


class IdentityAndValidationTests(unittest.TestCase):
    def setUp(self):
        self.features, self.cases = software_test_table()

    def test_ct_feature_injection_is_rejected(self):
        self.features["ct_bone_fraction"] = .2
        with self.assertRaisesRegex(ValueError, "whitelist"):
            tq.validate_table(self.features, self.cases)
        with self.assertRaisesRegex(ValueError, "whitelist"):
            tq.FixedQAModel(["bone_mae_hu"])

    def test_duplicate_cases_fail_after_whitespace_normalization(self):
        cases = pd.concat([self.cases, self.cases.iloc[[0]]], ignore_index=True)
        cases.loc[len(cases) - 1, "case_id"] += " "
        with self.assertRaisesRegex(ValueError, "duplicate"):
            tq.validate_table(self.features, cases)

    def test_case_omission_and_center_relabel_fail(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            tq.validate_table(self.features.iloc[:-1], self.cases)
        self.features.loc[0, "center"] = "WRONG_CENTER"
        with self.assertRaisesRegex(ValueError, "Center assignments"):
            tq.validate_table(self.features, self.cases)

    def test_infinite_features_and_missing_targets_fail(self):
        for column, value in [("mean_range_hu", np.nan), ("pred_soft_mean_range_hu", np.inf),
                              ("full_mae_hu", np.nan), ("bone_mae_hu", -1)]:
            frame = self.features.copy()
            frame.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                tq.validate_table(frame, self.cases)

    def test_structural_region_missingness_is_explicit(self):
        self.features.loc[0, "pred_soft_mean_range_hu"] = np.nan
        validated = tq.validate_table(self.features, self.cases)
        self.assertTrue(validated.pred_soft_mean_range_hu.isna().any())
        self.features.loc[0, "pred_bone_mean_range_hu"] = np.nan
        with self.assertRaisesRegex(ValueError, "Structural missingness"):
            tq.validate_table(self.features, self.cases)


class LocoTests(unittest.TestCase):
    def setUp(self):
        features, cases = software_test_table()
        self.table = tq.validate_table(features, cases)

    def test_test_target_cannot_change_predictions_or_fitted_parameters(self):
        first, _, audit1 = tq.fit_loco(self.table)
        changed = self.table.copy()
        changed.loc[changed.center == "C", rq.TARGETS] += 100000
        second, _, audit2 = tq.fit_loco(changed)
        heldout1 = first.loc[first.center == "C"].reset_index(drop=True)
        heldout2 = second.loc[second.center == "C"].reset_index(drop=True)
        np.testing.assert_allclose(heldout1.predicted_mae_hu, heldout2.predicted_mae_hu)
        self.assertEqual([a for a in audit1 if a["heldout_center"] == "C"],
                         [a for a in audit2 if a["heldout_center"] == "C"])

    def test_test_features_do_not_change_imputer_scaler_or_ridge(self):
        _, _, audit1 = tq.fit_loco(self.table)
        changed = self.table.copy()
        selected = changed.center == "C"
        for column in rq.GLOBAL_FEATURES:
            changed.loc[selected, column] *= 10000
        _, _, audit2 = tq.fit_loco(changed)
        self.assertEqual([a for a in audit1 if a["heldout_center"] == "C"],
                         [a for a in audit2 if a["heldout_center"] == "C"])

    def test_training_median_then_log1p_then_scaler(self):
        train = self.table.loc[self.table.center != "C"].copy()
        train.loc[train.index[0], "pred_soft_mean_range_hu"] = np.nan
        model = tq.FixedQAModel(rq.REGIONAL_FEATURES).fit(train, "bone_mae_hu")
        x = train[rq.REGIONAL_FEATURES].to_numpy(dtype=float)
        medians = np.nanmedian(x, axis=0)
        expected = np.log1p(np.where(np.isnan(x), medians, x)).mean(axis=0)
        np.testing.assert_allclose(model.medians, medians)
        np.testing.assert_allclose(model.scaler.mean_, expected)
        self.assertNotIn("SOFTWARE_TEST_C0", model.audit["train_case_ids"])

    def test_all_missing_training_feature_zero_is_recorded(self):
        train = self.table.loc[self.table.center != "C"].copy()
        train["pred_soft_mean_range_hu"] = np.nan
        model = tq.FixedQAModel(rq.REGIONAL_FEATURES).fit(train, "bone_mae_hu")
        self.assertIn("pred_soft_mean_range_hu", model.audit["all_missing_training_features_filled_zero"])
        self.assertEqual(model.audit["imputer_medians"]["pred_soft_mean_range_hu"], 0)
        self.assertTrue(np.isfinite(model.predict(self.table.loc[self.table.center == "C"])[0]).all())

    def test_negative_raw_predictions_are_retained_and_clipped(self):
        train = pd.DataFrame({"case_id": ["SOFTWARE_TEST_1", "SOFTWARE_TEST_2"],
                              "mean_range_hu": [0, 1], "bone_mae_hu": [10, 1]})
        model = tq.FixedQAModel(["mean_range_hu"]).fit(train, "bone_mae_hu")
        pred, raw = model.predict(pd.DataFrame({"mean_range_hu": [10000]}))
        self.assertLess(raw[0], 0)
        self.assertEqual(pred[0], 0)

    def test_complete_predictions_and_all_fold_failures_are_reported(self):
        predictions, folds, _ = tq.fit_loco(self.table)
        self.assertEqual(len(folds), 3 * 2 * 4)
        self.assertEqual(len(predictions), len(self.table) * 2 * 4)
        self.assertTrue(folds.status.eq("ok").all())
        only_one_center = self.table.loc[self.table.center == "A"]
        failed_predictions, failed_folds, _ = tq.fit_loco(only_one_center)
        self.assertEqual(len(failed_folds), 8)
        self.assertTrue(failed_folds.status.eq("failed").all())
        self.assertEqual(len(failed_predictions), len(only_one_center) * 8)
        self.assertTrue(tq.summarize(failed_predictions).prediction_mae_hu.isna().all())

    def test_bootstrap_preserves_center_weights_and_pairing(self):
        lo, hi = tq.paired_bootstrap(np.array([-2., -2., 3.]), np.array(["A", "A", "B"]), 5000, 123)
        self.assertAlmostEqual(lo, -1 / 3)
        self.assertAlmostEqual(hi, -1 / 3)

    def test_cli_pipeline_writes_complete_audit_using_software_fixtures_only(self):
        with tempfile.TemporaryDirectory(prefix="SOFTWARE_TEST_ONLY_") as d:
            root = Path(d)
            self.table.to_csv(root / "features.csv", index=False)
            self.table[["case_id", "center"]].to_csv(root / "cases.csv", index=False)
            report = tq.run(root / "features.csv", root / "cases.csv", root / "output", software_test_only=True)
            self.assertEqual(report["status"], "COMPLETE_SOFTWARE_TEST_ONLY")
            self.assertEqual(report["n_expected_folds"], 24)
            paired = pd.read_csv(root / "output" / "paired_comparisons.csv")
            self.assertEqual(len(paired), 6 * 2 * 4)
            self.assertTrue(paired.n_bootstrap.eq(5000).all())
            self.assertFalse(any("auroc" in c.lower() for c in paired.columns))
            saved = json.loads((root / "output" / "provenance.json").read_text())
            self.assertTrue(saved["no_hyperparameter_search"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
