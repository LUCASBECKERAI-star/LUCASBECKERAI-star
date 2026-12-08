#!/usr/bin/env python3
"""Post-hoc technical evaluation; no diagnostic or external-validation claim.

Consumes genuine, common-grid float32 exports from the parity/stress harness.
Reference CT is used ONLY to define evaluation targets/strata. Runtime feature
extraction is a separate function that never receives a CT array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

VERSION = "regional-qa-exploratory-20261208-v2-identity-gate"
EXPECTED_SYNTHESIS_MODEL_SHA256 = "52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda"
GLOBAL_FEATURES = ["mean_range_hu", "p95_range_hu", "mean_mad_hu"]
REGIONAL_FEATURES = GLOBAL_FEATURES + [
    "pred_bone_fraction", "pred_bone_mean_range_hu", "pred_bone_p95_range_hu",
    "pred_bone_mean_mad_hu", "pred_soft_mean_range_hu", "pred_low_mean_range_hu",
    "pred_interface_mean_range_hu", "pred_bone_missing", "pred_interface_missing",
]
FEATURE_GROUPS = {
    "constant_train_median": [],
    "mean_range_alone": ["mean_range_hu"],
    "global3": GLOBAL_FEATURES,
    "regional12": REGIONAL_FEATURES,
}
TARGETS = ["bone_mae_hu", "full_mae_hu"]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def verify_case_source(case_id, center, npz_path, manifest_path=None):
    """Bind every evaluation row to its original completed inference manifest.

    Hashing an arbitrary file after analysis is not an identity check. Reject a
    renamed/swapped NPZ, a mismatched patient or center, an unfinished inference,
    a different checkpoint, or changed bytes BEFORE loading research arrays.
    """
    npz_path = Path(npz_path).resolve()
    manifest_path = (Path(manifest_path).resolve() if manifest_path is not None
                     else npz_path.parent / "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("case_id") != case_id or manifest.get("center") != center:
        raise ValueError(f"Inference identity mismatch for {case_id}/{center}")
    if manifest.get("status") != "complete_trace_no_parity_claim":
        raise ValueError(f"Incomplete inference provenance for {case_id}")
    if manifest.get("model_sha256") != EXPECTED_SYNTHESIS_MODEL_SHA256:
        raise ValueError(f"Synthesis checkpoint identity mismatch for {case_id}")
    description = manifest.get("case_npz", {})
    if not description.get("path") or not description.get("sha256"):
        raise ValueError(f"Missing original NPZ identity for {case_id}")
    recorded_path = Path(description["path"])
    if not recorded_path.is_absolute():
        recorded_path = manifest_path.parent / recorded_path
    if recorded_path.resolve() != npz_path:
        raise ValueError(f"NPZ path differs from original inference manifest for {case_id}")
    actual = sha256(npz_path)
    if actual != description["sha256"]:
        raise ValueError(f"NPZ bytes differ from original inference manifest for {case_id}")
    if "bytes" in description and int(description["bytes"]) != npz_path.stat().st_size:
        raise ValueError(f"NPZ size differs from original inference manifest for {case_id}")
    return {"case_id": case_id, "center": center, "file": str(npz_path), "sha256": actual,
            "inference_manifest": str(manifest_path), "inference_manifest_sha256": sha256(manifest_path),
            "model_sha256": manifest["model_sha256"], "identity_verified_before_array_loading": True}


def validate_runtime_arrays(planes, mask):
    """Validate CT-free runtime inputs before computing any feature."""
    if mask.ndim != 3 or planes.shape != (3,) + mask.shape:
        raise ValueError("Three planes must share the input model grid")
    if not np.all(np.isfinite(mask)) or np.any(mask < 0) or np.any(mask > 1):
        raise ValueError("Mask must be finite in [0,1], including fractional edges")
    support = mask != 0
    if not support.any():
        raise ValueError("Empty mask")
    if not np.all(np.isfinite(planes)):
        raise ValueError("Nonfinite predictions; do not silently drop errors")
    return support


def validate_arrays(mr, ct, mask, planes):
    if mr.ndim != 3 or mr.shape != ct.shape or mr.shape != mask.shape:
        raise ValueError("MRI, CT, mask must share a 3D model grid")
    support = validate_runtime_arrays(planes, mask)
    if not np.all(np.isfinite(mr)):
        raise ValueError("Nonfinite MRI; do not silently drop errors")
    if not np.all(np.isfinite(ct[support])):
        raise ValueError("Nonfinite CT inside evaluation mask")
    return support


def fusion_maps(planes):
    fused = np.median(planes, axis=0).astype(np.float32)
    spread = np.ptp(planes, axis=0).astype(np.float32)
    mad = np.median(np.abs(planes - fused), axis=0).astype(np.float32)
    if not all(np.all(np.isfinite(a)) for a in (fused, spread, mad)):
        raise ValueError("Nonfinite fusion/disagreement maps, possibly numeric overflow")
    return fused, spread, mad


def interface_proxy(bone, support):
    # Grid-voxel morphology, deliberately not described as an anatomical region
    # or as a physical-mm boundary; mask exterior is explicitly excluded.
    return support & (ndimage.binary_dilation(bone, iterations=2)
                      ^ ndimage.binary_erosion(bone, iterations=2))


def runtime_features(planes, mask):
    """CT-free features conditional on the supplied mask's provenance.

    A dataset-provided mask is not automatically an MRI-derived runtime mask.
    That provenance must remain explicit in the report.
    """
    support = validate_runtime_arrays(planes, mask)
    fused, spread, mad = fusion_maps(planes)
    bone = support & (fused >= 200)
    soft = support & (fused >= -200) & (fused < 200)
    low = support & (fused < -200)
    boundary = interface_proxy(bone, support)
    def avg(a, m):
        return float(np.mean(a[m], dtype=np.float64)) if m.any() else float("nan")
    def p95(a, m):
        return float(np.percentile(a[m], 95)) if m.any() else float("nan")
    return {
        "mean_range_hu": avg(spread, support),
        "p95_range_hu": p95(spread, support),
        "mean_mad_hu": avg(mad, support),
        "pred_bone_fraction": float(bone.sum() / support.sum()),
        "pred_bone_mean_range_hu": avg(spread, bone),
        "pred_bone_p95_range_hu": p95(spread, bone),
        "pred_bone_mean_mad_hu": avg(mad, bone),
        "pred_soft_mean_range_hu": avg(spread, soft),
        "pred_low_mean_range_hu": avg(spread, low),
        "pred_interface_mean_range_hu": avg(spread, boundary),
        "pred_bone_missing": int(not bone.any()),
        "pred_interface_missing": int(not boundary.any()),
    }


def metric_block(ct, prediction, selected):
    n = int(selected.sum())
    if not n:
        return {"n_voxels": 0, "mae_hu": np.nan, "bias_hu": np.nan, "rmse_hu": np.nan}
    d = prediction[selected].astype(np.float64) - ct[selected]
    return {"n_voxels": n, "mae_hu": float(np.abs(d).mean()),
            "bias_hu": float(d.mean()), "rmse_hu": float(np.sqrt(np.mean(d * d)))}


def rank_correlation(a, b):
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def evaluate_case(case_id, center, mr, ct, mask, planes, max_voxels=500000):
    if not isinstance(case_id, str) or not case_id.strip() or not isinstance(center, str) or not center.strip():
        raise ValueError("Case ID and center must be nonempty strings")
    if not isinstance(max_voxels, (int, np.integer)) or max_voxels < 1:
        raise ValueError("max_voxels must be a positive integer")
    support = validate_arrays(mr, ct, mask, planes)
    fused, spread, mad = fusion_maps(planes)
    bone = support & (ct >= 200)
    disjoint = {
        "ct_lt_minus200": support & (ct < -200),
        "ct_minus200_to_lt200": support & (ct >= -200) & (ct < 200),
        "ct_200_to_lt500": support & (ct >= 200) & (ct < 500),
        "ct_ge500": support & (ct >= 500),
    }
    regions = {"full_valid": support, **disjoint, "ct_bone_ge200": bone,
               "ct_bone_interface_proxy_2_modelvoxels": interface_proxy(bone, support)}
    # Identity must hold without rounded values; groups cover each masked voxel once.
    if not np.array_equal(sum(x.astype(np.uint8) for x in disjoint.values()), support.astype(np.uint8)):
        raise AssertionError("Intensity strata are not disjoint/exhaustive")
    error = np.abs(np.subtract(fused, ct, dtype=np.float64))
    rows = []
    rng_seed = int.from_bytes(hashlib.sha256(case_id.encode()).digest()[:8], "little")
    for region_name, selected in regions.items():
        indices = np.flatnonzero(selected)
        sampled = indices
        if indices.size > max_voxels:
            # Same indices for both scores; fixed seed, no outcome-based selection.
            rng = np.random.default_rng(rng_seed)
            sampled = rng.choice(indices, max_voxels, replace=False)
        e = error.ravel()[sampled]
        r = spread.ravel()[sampled]
        m = mad.ravel()[sampled]
        common = {"case_id": case_id, "center": center, "region": region_name}
        for pred_name, pred in [("plane0", planes[0]), ("plane1", planes[1]),
                                ("plane2", planes[2]), ("median_fusion", fused)]:
            row = {**common, "prediction": pred_name, **metric_block(ct, pred, selected)}
            if pred_name == "median_fusion":
                row.update({"correlation_sample_n": int(sampled.size),
                            "rho_range_error": rank_correlation(r, e),
                            "rho_mad_error": rank_correlation(m, e),
                            "zero_range_and_error_ge200_n": int(np.sum(selected & (spread == 0) & (error >= 200)))})
            rows.append(row)
    features = {"case_id": case_id, "center": center, **runtime_features(planes, mask)}
    for target, selected in [("full_mae_hu", support), ("bone_mae_hu", bone)]:
        features[target] = metric_block(ct, fused, selected)["mae_hu"]
    drows = [r for r in rows if r["prediction"] == "median_fusion" and r["region"] in disjoint]
    contribution = sum(r["n_voxels"] * r["mae_hu"] for r in drows if r["n_voxels"] > 0) / support.sum()
    if not np.isclose(contribution, features["full_mae_hu"], rtol=1e-6, atol=1e-6):
        raise AssertionError("Regional error decomposition does not reproduce total error")
    return rows, features


def load_manifest(path):
    path = Path(path).resolve()
    table = pd.read_csv(path, dtype={"case_id": str, "center": str})
    if not {"case_id", "center", "npz_path"}.issubset(table.columns):
        raise ValueError("Manifest requires case_id,center,npz_path")
    for column in ("case_id", "center"):
        table[column] = table[column].str.strip()
    if table.case_id.isna().any() or table.center.isna().any() or table.case_id.duplicated().any():
        raise ValueError("Missing/duplicate case IDs or centers")
    if table.case_id.eq("").any() or table.center.eq("").any() or table.npz_path.isna().any():
        raise ValueError("Missing case ID, center, or NPZ path")
    if not len(table):
        raise ValueError("Empty manifest")
    paths = []
    for value in table.npz_path:
        p = Path(value)
        paths.append((path.parent / p).resolve() if not p.is_absolute() else p)
    table["npz_path"] = paths
    if table.npz_path.duplicated().any():
        raise ValueError("Two cases refer to one NPZ")
    if "manifest_path" in table.columns:
        if table.manifest_path.isna().any():
            raise ValueError("Missing original inference manifest path")
        table["manifest_path"] = [(path.parent / Path(value)).resolve() if not Path(value).is_absolute()
                                  else Path(value).resolve() for value in table.manifest_path]
    else:
        table["manifest_path"] = [p.parent / "manifest.json" for p in paths]
    return table


def evaluate_manifest(manifest, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    table = load_manifest(manifest)
    rows, feats, sources = [], [], []
    for row in table.itertuples():
        source = verify_case_source(row.case_id, row.center, row.npz_path, row.manifest_path)
        with np.load(row.npz_path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in ("mr", "ct", "mask", "plane0", "plane1", "plane2")}
        r, f = evaluate_case(row.case_id, row.center, arrays["mr"], arrays["ct"], arrays["mask"],
                             np.stack([arrays[k] for k in ("plane0", "plane1", "plane2")]))
        rows.extend(r)
        feats.append(f)
        sources.append(source)
    pd.DataFrame(rows).to_csv(out / "regional_metrics.csv", index=False)
    pd.DataFrame(feats).to_csv(out / "regional_features_targets.csv", index=False)
    report = {"analysis_version": VERSION, "n_cases": len(table), "sources": sources,
              "manifest_sha256": sha256(manifest), "python": sys.version,
              "platform": platform.platform(), "status": "EXPLORATORY_TECHNICAL_ANALYSIS",
              "scope": "Model-grid intensity classes, not anatomical segmentations. No CT-equivalence claim.",
              "mask_warning": "Features require the supplied mask. MRI-only mask provenance is not established by this script."}
    (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    evaluate_manifest(args.manifest, args.out)


if __name__ == "__main__":
    main()
