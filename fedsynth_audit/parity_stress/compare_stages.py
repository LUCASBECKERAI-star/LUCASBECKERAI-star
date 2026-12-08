#!/usr/bin/env python3
"""Compare separately produced real traces, or Slicer repeatability traces.

No numerical acceptance threshold is invented. Without a supplied policy this
reports differences and integrity only, with status NOT_ADJUDICATED.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from audit_common import sha256, write_json

REQUIRED = ["mri_native", "mask_native", "mri_n4", "mri_crop", "mri_resize", "mri_pad", "mri_normalized",
            "mask_crop", "mask_resize", "mask_pad", "plane0", "plane1", "plane2", "median_fusion", "crossplane_range"]


def load_manifest(directory):
    manifest_path = Path(directory) / "manifest.json"
    m = json.loads(manifest_path.read_text())
    if m.get("status") != "complete_trace_no_parity_claim":
        raise ValueError(f"Not a complete trace: {manifest_path}")
    return m


def load_stage(directory, m, name):
    desc = m["stages"][name]
    path = (Path(directory) / desc["path"]).resolve()
    if path.parent != Path(directory).resolve():
        raise ValueError("Stage path escapes trace directory")
    if sha256(path) != desc["sha256"]:
        raise ValueError(f"Hash mismatch: {path}")
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(a.shape) != desc["shape"] or str(a.dtype) != desc["dtype"]:
        raise ValueError(f"Stage shape/dtype mismatch: {path}")
    return a


def difference(a, b, region=None, atol=None, rtol=None):
    if a.shape != b.shape:
        return {"same_shape": False, "shape_a": list(a.shape), "shape_b": list(b.shape)}
    if region is not None:
        a, b = a[region], b[region]
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not np.isfinite(aa).all() or not np.isfinite(bb).all():
        return {"same_shape": True, "finite": False}
    d = np.abs(aa-bb).ravel()
    result = {"same_shape": True, "finite": True, "n": int(d.size),
              "n_nonidentical": int(np.count_nonzero(d)), "exact_equal": bool(not np.any(d)),
              "mean_abs_difference": float(d.mean()) if d.size else None,
              "p95_abs_difference": float(np.percentile(d, 95)) if d.size else None,
              "p99_abs_difference": float(np.percentile(d, 99)) if d.size else None,
              "max_abs_difference": float(d.max()) if d.size else None}
    if atol is not None and rtol is not None:
        # Symmetric relative tolerance; neither implementation is assumed ground truth.
        tolerance = atol + rtol * np.maximum(np.abs(aa), np.abs(bb))
        result.update(atol=atol, rtol=rtol, n_exceeding_tolerance=int(np.count_nonzero(np.abs(aa-bb) > tolerance)),
                      within_declared_tolerance=bool(np.all(np.abs(aa-bb) <= tolerance)))
    return result


def compare(directory_a, directory_b, policy=None):
    a, b = load_manifest(directory_a), load_manifest(directory_b)
    if a["case_id"] != b["case_id"] or a.get("model_sha256") != b.get("model_sha256"):
        raise ValueError("Case or model differs; this is not a technical parity comparison")
    for key in ("mr", "mask"):
        if a.get("inputs", {}).get(key, {}).get("sha256") != b.get("inputs", {}).get(key, {}).get("sha256"):
            raise ValueError(f"Different source bytes for {key}; align inputs before comparison")
        if not a.get("inputs", {}).get(key, {}).get("sha256"):
            raise ValueError(f"Missing source hash for {key}")
    if policy is not None:
        if not policy.get("rationale") or not policy.get("declared_at"):
            raise ValueError("Policy needs declared_at and rationale; do not select tolerances after seeing differences")
        if set(REQUIRED) - set(policy.get("stages", {})):
            raise ValueError("Policy must cover every required stage")
        for stage, values in policy["stages"].items():
            if any(not isinstance(values.get(k), (int, float)) or not np.isfinite(values[k]) or values[k] < 0 for k in ("atol", "rtol")):
                raise ValueError(f"Invalid tolerance for {stage}")
    rows = {}
    mask = None
    if "mask_pad" in a["stages"]:
        mask = load_stage(directory_a, a, "mask_pad")
    for name in REQUIRED:
        if name not in a["stages"] or name not in b["stages"]:
            rows[name] = {"missing": True}
            continue
        x, y = load_stage(directory_a, a, name), load_stage(directory_b, b, name)
        tol = policy["stages"][name] if policy else {}
        row = {"all_voxels": difference(x, y, **tol)}
        if mask is not None and name in ("mri_normalized", "mask_pad", "plane0", "plane1", "plane2", "median_fusion", "crossplane_range") and x.shape == mask.shape:
            row["inside_reference_nonzero_mask"] = difference(x, y, mask != 0, **tol)
            row["outside_reference_mask"] = difference(x, y, mask == 0, **tol)
        rows[name] = row
    mask_semantics = {"comparable": False}
    if "mask_pad" in a["stages"] and "mask_pad" in b["stages"]:
        ma = load_stage(directory_a, a, "mask_pad")
        mb = load_stage(directory_b, b, "mask_pad")
        if ma.shape == mb.shape:
            same_activation = all(np.array_equal(np.any(ma == 1, axis=tuple(j for j in range(3) if j != i)),
                                                 np.any(mb == 1, axis=tuple(j for j in range(3) if j != i)))
                                  for i in range(3))
            mask_semantics = {"comparable": True,
                              "same_exact_zero_support": bool(np.array_equal(ma == 0, mb == 0)),
                              "same_exact_one_slice_activation": bool(same_activation)}
    mask_equal = bool(mask_semantics.get("same_exact_zero_support") and mask_semantics.get("same_exact_one_slice_activation"))
    if policy is None:
        status = "NOT_ADJUDICATED_NO_DECLARED_TOLERANCES"
    elif not mask_equal or any(r.get("missing") or not r.get("all_voxels", {}).get("within_declared_tolerance", False) for r in rows.values()):
        status = "DIFFERENCE_OR_MISSING_STAGE_REQUIRES_INVESTIGATION"
    else:
        status = "WITHIN_DECLARED_STAGE_TOLERANCES_FOR_THIS_CASE_ONLY"
    return {"case_id": a["case_id"], "status": status,
            "implementation_a": a["implementation"], "implementation_b": b["implementation"],
            "manifest_a_sha256": sha256(Path(directory_a)/"manifest.json"),
            "manifest_b_sha256": sha256(Path(directory_b)/"manifest.json"),
            "policy": policy, "comparisons": rows, "mask_semantics": mask_semantics,
            "slice_activation_counts_a": a.get("slice_activation_counts"),
            "slice_activation_counts_b": b.get("slice_activation_counts"),
            "scope": "Same input bytes and checkpoint; does not establish HU accuracy, native geometry, or diagnostic equivalence"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--policy", type=Path)
    args = p.parse_args()
    policy = json.loads(args.policy.read_text()) if args.policy else None
    if args.out.exists():
        p.error("Refusing to overwrite an existing comparison")
    result = compare(args.a, args.b, policy)
    write_json(args.out, result)
    print(result["status"])


if __name__ == "__main__":
    main()
