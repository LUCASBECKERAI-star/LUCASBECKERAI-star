#!/usr/bin/env python3
"""Partition technical sCT error without changing the original evaluation mask.

Low-CT connectivity is operational: it is NOT anatomical proof of exterior or
interior air. Labels are computed on the whole model cube, including padding,
and only the original nonzero mask support contributes to evaluation metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
import scipy

from regionalqa.regional_qa import clean_json, load_manifest, sha256, validate_arrays, verify_case_source

VERSION = "error-origin-connectivity-20261208-v2-identity-gate"
LOW_THRESHOLD_HU = -200.0
CONNECTIVITY = 6


def low_connectivity(ct):
    if ct.ndim != 3 or not np.isfinite(ct).all():
        raise ValueError("Connectivity requires finite CT throughout the complete 3D cube")
    low = ct < LOW_THRESHOLD_HU
    labels, n_components = ndimage.label(low, structure=ndimage.generate_binary_structure(3, 1))
    faces = [labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
             labels[:, -1].ravel(), labels[:, :, 0].ravel(), labels[:, :, -1].ravel()]
    boundary_labels = np.unique(np.concatenate(faces))
    boundary_labels = boundary_labels[boundary_labels != 0]
    touches = np.zeros(n_components + 1, dtype=bool)
    touches[boundary_labels] = True
    border = low & touches[labels]
    nonborder = low & ~touches[labels]
    return border, nonborder, {"low_components_whole_cube": int(n_components),
                               "low_components_touching_cube_border": int(len(boundary_labels)),
                               "low_components_not_touching_cube_border": int(n_components - len(boundary_labels))}


def partition_error(case_id, center, mr, ct, mask, planes):
    support = validate_arrays(mr, ct, mask, planes)
    border, nonborder, topology = low_connectivity(ct)
    fused = np.median(planes, axis=0).astype(np.float32)
    if not np.isfinite(fused).all():
        raise ValueError("Nonfinite median fusion")
    groups = {
        "ct_lt_minus200_border_connected_6": support & border,
        "ct_lt_minus200_not_border_connected_6": support & nonborder,
        "ct_minus200_to_lt200": support & (ct >= -200) & (ct < 200),
        "ct_200_to_lt500": support & (ct >= 200) & (ct < 500),
        "ct_ge500": support & (ct >= 500),
    }
    membership = sum(g.astype(np.uint8) for g in groups.values())
    if not np.array_equal(membership, support.astype(np.uint8)):
        raise AssertionError("Error partition is not disjoint and exhaustive on original support")
    n_total = int(support.sum())
    diff = np.subtract(fused, ct, dtype=np.float64)
    total_abs = float(np.abs(diff[support]).sum(dtype=np.float64))
    rows = []
    for name, selected in [("full_original_support", support), *groups.items()]:
        n = int(selected.sum())
        absolute_sum = float(np.abs(diff[selected]).sum(dtype=np.float64))
        rows.append({"case_id": case_id, "center": center, "group": name,
                     "partition_member": name != "full_original_support", "n_voxels": n,
                     "fraction_original_support": n / n_total,
                     "mean_ct_hu": float(np.mean(ct[selected], dtype=np.float64)) if n else np.nan,
                     "mean_sct_hu": float(np.mean(fused[selected], dtype=np.float64)) if n else np.nan,
                     "mae_hu": absolute_sum / n if n else np.nan,
                     "bias_sct_minus_ct_hu": float(diff[selected].mean()) if n else np.nan,
                     "absolute_error_sum_hu_voxels": absolute_sum,
                     "absolute_error_contribution_to_full_mae_hu": absolute_sum / n_total,
                     "fraction_total_absolute_error": absolute_sum / total_abs if total_abs > 0 else np.nan})
    full, parts = rows[0], rows[1:]
    checks = {
        "partition_voxel_count_matches": sum(r["n_voxels"] for r in parts) == n_total,
        "mae_contribution_sum_matches": bool(np.isclose(sum(r["absolute_error_contribution_to_full_mae_hu"] for r in parts),
                                                         full["mae_hu"], rtol=1e-10, atol=1e-8)),
        "weighted_bias_matches": bool(np.isclose(sum(r["fraction_original_support"] * r["bias_sct_minus_ct_hu"]
                                                     for r in parts if r["n_voxels"]),
                                                 full["bias_sct_minus_ct_hu"], rtol=1e-10, atol=1e-8)),
        "weighted_mean_ct_matches": bool(np.isclose(sum(r["fraction_original_support"] * r["mean_ct_hu"]
                                                        for r in parts if r["n_voxels"]),
                                                    full["mean_ct_hu"], rtol=1e-10, atol=1e-8)),
        "weighted_mean_sct_matches": bool(np.isclose(sum(r["fraction_original_support"] * r["mean_sct_hu"]
                                                         for r in parts if r["n_voxels"]),
                                                     full["mean_sct_hu"], rtol=1e-10, atol=1e-8)),
    }
    if not all(checks.values()):
        raise AssertionError(f"Error decomposition identity failed: {checks}")
    return rows, {"case_id": case_id, "center": center, "mask_support_definition": "original mask != 0",
                  "n_original_support": n_total, "mask_fractional_voxels": int(np.count_nonzero((mask > 0) & (mask < 1))),
                  **topology, **checks}


def run(manifest, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = {"analysis_version": VERSION, "status": "STARTING", "script_sha256": sha256(__file__),
              "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
              "scope": "Post-hoc descriptive technical error attribution, not an anatomical or clinical validation.",
              "connectivity": "6-connected in 3D; low-CT labels on the entire model cube including padding.",
              "mask_policy": "Original nonzero mask support unchanged. No mask replacement, erosion, or error-based exclusions.",
              "low_ct_warning": "Border connectivity/intensity classes do not prove exterior/interior air; crop, padding, resampling, partial volume and low-CT paths can change connectivity."}
    rows, statuses, checks, sources = [], [], [], []
    try:
        table = load_manifest(manifest)
        report["manifest_sha256"] = sha256(manifest)
        for case in table.itertuples():
            try:
                source = verify_case_source(case.case_id, case.center, case.npz_path, case.manifest_path)
                with np.load(case.npz_path, allow_pickle=False) as z:
                    arrays = {key: z[key] for key in ("mr", "ct", "mask", "plane0", "plane1", "plane2")}
                block, audit = partition_error(case.case_id, case.center, arrays["mr"], arrays["ct"], arrays["mask"],
                                                np.stack([arrays[f"plane{i}"] for i in range(3)]))
                rows.extend(block)
                checks.append(audit)
                sources.append(source)
                statuses.append({"case_id": case.case_id, "center": case.center, "status": "ok", "failure": ""})
            except Exception as exc:
                statuses.append({"case_id": case.case_id, "center": case.center, "status": "failed",
                                 "failure": f"{type(exc).__name__}: {exc}"})
        pd.DataFrame(rows).to_csv(out / "error_origin_by_case.csv", index=False)
        pd.DataFrame(statuses).to_csv(out / "case_status.csv", index=False)
        (out / "decomposition_checks.json").write_text(json.dumps(clean_json(checks), indent=2, allow_nan=False) + "\n")
        report.update({"status": "COMPLETE_DESCRIPTIVE_POSTHOC" if all(s["status"] == "ok" for s in statuses) else "INCOMPLETE_FAILED_CASES",
                       "n_expected": len(table), "n_success": len(checks), "sources": sources})
    except Exception as exc:
        report.update({"status": "FAILED_NO_VALID_ANALYSIS", "failure": f"{type(exc).__name__}: {exc}"})
        (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
        raise
    (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Same case_id,center,npz_path manifest as regional QA")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    report = run(args.manifest, args.out)
    print(json.dumps({key: report[key] for key in ("status", "n_expected", "n_success")}))
    if report["status"] != "COMPLETE_DESCRIPTIVE_POSTHOC":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
