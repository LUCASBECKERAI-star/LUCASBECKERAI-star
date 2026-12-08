#!/usr/bin/env python3
"""Fixed, post-hoc LOCO regression of case-level sCT error from CT-free features.

Targets are CT-derived evaluation labels. They are never feature inputs.
This program does not train a synthesis network, establish CT equivalence, or
provide external validation of the underlying synthesis checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from regional_qa import FEATURE_GROUPS, REGIONAL_FEATURES, TARGETS, clean_json, sha256

VERSION = "regional-qa-loco-fixed-20261208-v2-frozen-primary"
PRIMARY_MANIFEST_SHA256 = "f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437"
RIDGE_ALPHA = 1.0
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261208
STRUCTURAL_NAN_FEATURES = [
    "pred_bone_mean_range_hu", "pred_bone_p95_range_hu", "pred_bone_mean_mad_hu",
    "pred_soft_mean_range_hu", "pred_low_mean_range_hu", "pred_interface_mean_range_hu",
]
COMPARISONS = [
    ("mean_range_alone", "constant_train_median"),
    ("global3", "constant_train_median"),
    ("regional12", "constant_train_median"),
    ("global3", "mean_range_alone"),
    ("regional12", "mean_range_alone"),
    ("regional12", "global3"),
]
UNCERTAINTY_SCOPE = (
    "Descriptive percentile intervals from 5000 paired patient resamples within "
    "each observed center, conditional on the fitted LOCO models. No retraining "
    "in bootstrap; shared-training fold dependence, model-selection uncertainty, "
    "and variation across new centers are not represented. Post-hoc exploratory."
)


def normalized_ids(frame, label):
    frame = frame.copy()
    if not {"case_id", "center"}.issubset(frame.columns) or not len(frame):
        raise ValueError(f"{label}: nonempty case_id and center columns required")
    for column in ("case_id", "center"):
        if frame[column].isna().any():
            raise ValueError(f"{label}: missing {column}")
        frame[column] = frame[column].astype(str).str.strip()
        if frame[column].eq("").any():
            raise ValueError(f"{label}: empty {column}")
    if frame.case_id.duplicated().any():
        ids = frame.loc[frame.case_id.duplicated(keep=False), "case_id"].tolist()
        raise ValueError(f"{label}: duplicate case IDs: {ids}")
    return frame


def verify_primary_cohort(cases, primary_manifest_path):
    """Bind the actual fitting run to the original 162, not an arbitrary matching list."""
    if primary_manifest_path is None:
        raise ValueError("The original SHA256-pinned 162-case primary manifest is required")
    path = Path(primary_manifest_path)
    if sha256(path) != PRIMARY_MANIFEST_SHA256:
        raise ValueError("Primary manifest SHA256 differs from the frozen 162-case cohort")
    frozen = normalized_ids(pd.read_csv(path, dtype={"case_id": str, "center": str}), "frozen primary manifest")
    cases = normalized_ids(cases, "cases.csv")
    if len(frozen) != 162 or frozen.groupby("center").size().to_dict() != {"A": 54, "B": 54, "C": 54}:
        raise ValueError("The primary cohort must contain exactly 162 cases, 54 per center")
    if "cohort_role" not in frozen or not frozen.cohort_role.eq("primary_162_frozen").all():
        raise ValueError("Unexpected cohort role in primary manifest")
    expected = dict(zip(frozen.case_id, frozen.center))
    observed = dict(zip(cases.case_id, cases.center))
    if observed != expected:
        raise ValueError("Cases for fitting differ from the original frozen 162 IDs/centers")
    return {"primary_manifest_path": str(path.resolve()), "primary_manifest_sha256": PRIMARY_MANIFEST_SHA256,
            "n_cases": 162, "center_counts": {"A": 54, "B": 54, "C": 54}}


def validate_table(features, cases):
    """Require every frozen case exactly once; never silently drop hard cases."""
    cases = normalized_ids(cases, "cases.csv")
    features = normalized_ids(features, "feature table")
    allowed = {"case_id", "center", *REGIONAL_FEATURES, *TARGETS}
    if set(features.columns) != allowed:
        missing, extra = sorted(allowed - set(features.columns)), sorted(set(features.columns) - allowed)
        raise ValueError(f"Fixed feature whitelist mismatch; missing={missing}, unexpected={extra}")
    missing_ids = sorted(set(cases.case_id) - set(features.case_id))
    extra_ids = sorted(set(features.case_id) - set(cases.case_id))
    if missing_ids or extra_ids:
        raise ValueError(f"Incomplete case identity match; missing={missing_ids}, unexpected={extra_ids}")
    features = features.set_index("case_id").loc[cases.case_id].reset_index()
    expected_centers = cases.set_index("case_id").loc[features.case_id, "center"].to_numpy()
    if not np.array_equal(features.center.to_numpy(), expected_centers):
        raise ValueError("Center assignments differ between cases.csv and feature table")
    for column in [*REGIONAL_FEATURES, *TARGETS]:
        features[column] = pd.to_numeric(features[column], errors="raise")
        values = features[column].to_numpy(dtype=float)
        if np.isinf(values).any() or np.any(values[np.isfinite(values)] < 0):
            raise ValueError(f"Nonfinite/infinite or negative values in {column}")
        if column not in STRUCTURAL_NAN_FEATURES and not np.isfinite(values).all():
            ids = features.loc[~np.isfinite(values), "case_id"].tolist()
            raise ValueError(f"Nonfinite required column {column}; affected case IDs={ids}")
    if not features.pred_bone_fraction.between(0, 1).all():
        raise ValueError("pred_bone_fraction must be in [0,1]")
    for column in ("pred_bone_missing", "pred_interface_missing"):
        if not features[column].isin([0, 1]).all():
            raise ValueError(f"{column} must be a binary missingness indicator")
    bone_missing = features.pred_bone_missing.eq(1).to_numpy()
    if not np.array_equal(bone_missing, features.pred_bone_fraction.eq(0).to_numpy()):
        raise ValueError("Bone fraction and missingness indicator disagree")
    for column in ("pred_bone_mean_range_hu", "pred_bone_p95_range_hu", "pred_bone_mean_mad_hu"):
        if not np.array_equal(features[column].isna().to_numpy(), bone_missing):
            raise ValueError(f"Structural missingness is inconsistent in {column}")
    if not np.array_equal(features.pred_interface_mean_range_hu.isna().to_numpy(),
                          features.pred_interface_missing.eq(1).to_numpy()):
        raise ValueError("Interface feature and missingness indicator disagree")
    if (features.pred_bone_missing.gt(features.pred_interface_missing)).any():
        raise ValueError("A missing predicted bone region cannot have a bone interface")
    return features.sort_values(["center", "case_id"]).reset_index(drop=True)


class FixedQAModel:
    """Training-only preprocessing with fixed Ridge alpha and fixed clipping."""
    def __init__(self, feature_names):
        self.feature_names = list(feature_names)
        if any(name not in REGIONAL_FEATURES for name in self.feature_names):
            raise ValueError("A model attempted to use a feature outside the CT-free whitelist")

    def fit(self, train, target):
        if target not in TARGETS:
            raise ValueError("Only the two fixed CT evaluation targets are allowed")
        y = train[target].to_numpy(dtype=float)
        if y.size < 1 or not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError("At least one finite, nonnegative training target is required")
        self.audit = {"n_train": len(y), "feature_names": self.feature_names,
                      "train_case_ids": train.case_id.tolist(),
                      "train_target_median": float(np.median(y)),
                      "alpha": RIDGE_ALPHA, "prediction_clipping": "max(0, raw_prediction)"}
        if not self.feature_names:
            return self
        x = train[self.feature_names].to_numpy(dtype=float)
        if np.isinf(x).any() or np.any(x[np.isfinite(x)] < 0):
            raise ValueError("Invalid training features")
        self.medians = np.array([np.median(col[~np.isnan(col)]) if np.any(~np.isnan(col)) else 0.
                                 for col in x.T])
        self.audit.update({
            "imputer_medians": dict(zip(self.feature_names, self.medians.tolist())),
            "all_missing_training_features_filled_zero": [n for n, col in zip(self.feature_names, x.T)
                                                          if np.isnan(col).all()],
            "training_missing_counts": dict(zip(self.feature_names, np.isnan(x).sum(axis=0).tolist())),
            "training_n_not_greater_than_feature_count": bool(len(y) <= len(self.feature_names)),
        })
        transformed = np.log1p(np.where(np.isnan(x), self.medians, x))
        self.scaler = StandardScaler().fit(transformed)
        self.model = Ridge(alpha=RIDGE_ALPHA).fit(self.scaler.transform(transformed), y)
        self.audit.update({"scaler_mean_after_log1p": self.scaler.mean_.tolist(),
                           "scaler_scale_after_log1p": self.scaler.scale_.tolist(),
                           "ridge_coefficients": self.model.coef_.tolist(),
                           "ridge_intercept": float(self.model.intercept_)})
        return self

    def predict(self, test):
        # Intentionally never reads target values from test.
        if not self.feature_names:
            raw = np.full(len(test), self.audit["train_target_median"], dtype=float)
        else:
            x = test[self.feature_names].to_numpy(dtype=float)
            if np.isinf(x).any() or np.any(x[np.isfinite(x)] < 0):
                raise ValueError("Invalid test features")
            transformed = np.log1p(np.where(np.isnan(x), self.medians, x))
            raw = self.model.predict(self.scaler.transform(transformed))
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite model predictions")
        return np.maximum(raw, 0), raw


def fit_loco(table):
    """Return every expected fold and case, including explicit failed folds."""
    predictions, folds, audits = [], [], []
    centers = sorted(table.center.unique())
    for target in TARGETS:
        for heldout in centers:
            train = table.loc[table.center != heldout].copy()
            test = table.loc[table.center == heldout].copy()
            for group, names in FEATURE_GROUPS.items():
                common = {"target": target, "model": group, "heldout_center": heldout,
                          "n_train": len(train), "n_test": len(test)}
                try:
                    model = FixedQAModel(names).fit(train, target)
                    pred, raw = model.predict(test)
                    status, message = "ok", ""
                    audits.append({**common, **model.audit})
                except Exception as exc:
                    pred = raw = np.full(len(test), np.nan)
                    status, message = "failed", f"{type(exc).__name__}: {exc}"
                truth = test[target].to_numpy(dtype=float)
                mae = float(np.mean(np.abs(pred - truth))) if status == "ok" else np.nan
                folds.append({**common, "status": status, "failure": message,
                              "prediction_mae_hu": mae,
                              "n_predictions_clipped": int(np.sum(raw < 0)) if status == "ok" else 0})
                for case_id, actual, value, unclipped in zip(test.case_id, truth, pred, raw):
                    predictions.append({"case_id": case_id, "center": heldout, "target": target,
                                        "model": group, "observed_mae_hu": actual,
                                        "predicted_mae_hu": value, "raw_predicted_mae_hu": unclipped,
                                        "absolute_prediction_error_hu": abs(value - actual),
                                        "status": status, "failure": message})
    return pd.DataFrame(predictions), pd.DataFrame(folds), audits


def paired_bootstrap(delta, centers, n_bootstrap=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    delta, centers = np.asarray(delta, dtype=float), np.asarray(centers)
    if delta.size == 0 or delta.shape != centers.shape or not np.isfinite(delta).all():
        raise ValueError("Paired bootstrap requires aligned finite case-level differences")
    if n_bootstrap < 1:
        raise ValueError("At least one bootstrap replicate is required")
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_bootstrap, dtype=float)
    for center in sorted(set(centers)):
        subset = delta[centers == center]
        # Center counts remain fixed, preserving observed pooled weighting.
        totals += rng.choice(subset, size=(n_bootstrap, len(subset)), replace=True).sum(axis=1)
    lower, upper = np.quantile(totals / len(delta), [.025, .975])
    return float(lower), float(upper)


def summarize(predictions):
    rows = []
    for target in TARGETS:
        for group in FEATURE_GROUPS:
            selected = predictions.loc[(predictions.target == target) & (predictions.model == group)]
            for scope in ["pooled", *sorted(selected.center.unique())]:
                subset = selected if scope == "pooled" else selected.loc[selected.center == scope]
                complete = len(subset) > 0 and subset.status.eq("ok").all()
                error = subset.absolute_prediction_error_hu.to_numpy(dtype=float)
                signed = (subset.predicted_mae_hu - subset.observed_mae_hu).to_numpy(dtype=float)
                rows.append({"target": target, "model": group, "scope": scope,
                             "n_expected": len(subset), "n_success": int(subset.status.eq("ok").sum()),
                             "status": "complete" if complete else "incomplete_no_summary",
                             "prediction_mae_hu": float(error.mean()) if complete else np.nan,
                             "prediction_rmse_hu": float(np.sqrt(np.mean(signed ** 2))) if complete else np.nan,
                             "prediction_bias_hu": float(signed.mean()) if complete else np.nan})
    return pd.DataFrame(rows)


def compare_models(predictions, n_bootstrap=BOOTSTRAP_REPLICATES):
    rows = []
    for target in TARGETS:
        target_data = predictions.loc[predictions.target == target]
        for model, reference in COMPARISONS:
            selected = target_data.loc[target_data.model == model]
            reference_data = target_data.loc[target_data.model == reference]
            merged = selected.merge(reference_data, on=["case_id", "center", "target"],
                                    suffixes=("_model", "_reference"), validate="one_to_one")
            for scope in ["pooled", *sorted(merged.center.unique())]:
                subset = merged if scope == "pooled" else merged.loc[merged.center == scope]
                complete = len(subset) > 0 and subset.status_model.eq("ok").all() and subset.status_reference.eq("ok").all()
                common = {"target": target, "model": model, "reference": reference, "scope": scope,
                          "n_expected": len(subset), "n_bootstrap": n_bootstrap,
                          "status": "complete_descriptive_posthoc" if complete else "incomplete_no_comparison"}
                if complete:
                    delta = (subset.absolute_prediction_error_hu_model - subset.absolute_prediction_error_hu_reference).to_numpy()
                    seed_text = f"{BOOTSTRAP_SEED}|{target}|{model}|{reference}|{scope}"
                    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
                    lower, upper = paired_bootstrap(delta, subset.center.to_numpy(), n_bootstrap, seed)
                    common.update({"mean_delta_prediction_absolute_error_hu": float(delta.mean()),
                                   "conditional_ci95_lower_hu": lower, "conditional_ci95_upper_hu": upper,
                                   "n_cases_model_better": int(np.sum(delta < 0)),
                                   "n_cases_equal": int(np.sum(delta == 0))})
                rows.append(common)
    return pd.DataFrame(rows)


def run(features_path, cases_path, out, *, primary_manifest_path=None, software_test_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = {"analysis_version": VERSION, "status": "VALIDATING_INPUTS",
              "features_path": str(Path(features_path).resolve()), "cases_path": str(Path(cases_path).resolve()),
              "script_sha256": sha256(__file__), "feature_extractor_sha256": sha256(Path(__file__).with_name("regional_qa.py")),
              "python": sys.version, "platform": platform.platform(),
              "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
              "feature_groups": FEATURE_GROUPS, "target_order": TARGETS,
              "primary_target": "bone_mae_hu", "secondary_target": "full_mae_hu",
              "uncertainty_scope": UNCERTAINTY_SCOPE,
              "study_scope": "Post-hoc LOCO technical QA. Not independent validation of synthesis training provenance.",
              "mask_scope": "CT-free scalar extraction is conditional on supplied mask; MRI-only mask provenance is not certified.",
              "minimum_training_requirement": "One finite training case is the computational minimum only, not a power or adequacy criterion.",
              "prediction_policy": "All models use max(0, raw_prediction) fixed before this run. Raw predictions retained.",
              "missing_feature_policy": "Only structural regional NaN values allowed; training median imputation; all-missing training columns fixed to zero and recorded.",
              "no_hyperparameter_search": True, "binary_classification_or_auroc": False,
              "software_test_only": bool(software_test_only)}
    try:
        report.update({"features_sha256": sha256(features_path), "cases_sha256": sha256(cases_path)})
        features = pd.read_csv(features_path, dtype={"case_id": str, "center": str})
        cases = pd.read_csv(cases_path, dtype={"case_id": str, "center": str})
        if software_test_only:
            fixture_cases = normalized_ids(cases, "software fixture cases")
            if not fixture_cases.case_id.str.startswith("SOFTWARE_TEST_").all():
                raise ValueError("Software-only entry point refuses real patient case IDs")
            report["study_scope"] = "SOFTWARE TEST ONLY: artificial fixtures, no imaging study evidence"
        else:
            report["frozen_primary_verification"] = verify_primary_cohort(cases, primary_manifest_path)
        table = validate_table(features, cases)
        predictions, folds, audits = fit_loco(table)
        summary = summarize(predictions)
        paired = compare_models(predictions)
        predictions.to_csv(out / "loco_predictions.csv", index=False)
        folds.to_csv(out / "fold_status.csv", index=False)
        summary.to_csv(out / "model_summary.csv", index=False)
        paired.to_csv(out / "paired_comparisons.csv", index=False)
        (out / "fold_models.json").write_text(json.dumps(clean_json(audits), indent=2, allow_nan=False) + "\n")
        report.update({"status": "COMPLETE_EXPLORATORY_POSTHOC" if folds.status.eq("ok").all() else "INCOMPLETE_FAILED_FOLDS",
                       "n_cases": len(table), "n_centers": int(table.center.nunique()),
                       "center_counts": table.groupby("center").size().to_dict(),
                       "n_expected_folds": len(folds), "n_failed_folds": int(folds.status.ne("ok").sum()),
                       "n_bootstrap": BOOTSTRAP_REPLICATES})
        if software_test_only and report["status"] == "COMPLETE_EXPLORATORY_POSTHOC":
            report["status"] = "COMPLETE_SOFTWARE_TEST_ONLY"
    except Exception as exc:
        report.update({"status": "FAILED_NO_VALID_ANALYSIS", "failure": f"{type(exc).__name__}: {exc}"})
        (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
        raise
    (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True, help="Frozen complete case_id,center CSV; extra manifest columns ignored")
    parser.add_argument("--primary-manifest", type=Path, required=True, help="Original hash-pinned primary_162_frozen.csv")
    parser.add_argument("--out", type=Path, required=True, help="New output directory; existing results are never overwritten")
    args = parser.parse_args()
    report = run(args.features, args.cases, args.out, primary_manifest_path=args.primary_manifest)
    print(json.dumps({k: report[k] for k in ("status", "n_cases", "n_centers", "n_failed_folds")}))
    if report["status"] != "COMPLETE_EXPLORATORY_POSTHOC":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
