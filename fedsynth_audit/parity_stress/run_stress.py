#!/usr/bin/env python3
"""Recompute controlled stress arms from real headless NPZ inputs.

Output retains float32 MRI and all three sCT predictions; no anatomy is
generated for display and no synthetic software test is counted as a patient.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import time
import numpy as np
from audit_common import (ANALYSIS_VERSION, MODEL_SHA256, environment, require_model,
                          require_model_arrays, sha256, write_json)
from stress_conditions import condition_arrays, input_difference


def metrics(ct, prediction, ranges, mask):
    if not (ct.shape == prediction.shape == ranges.shape == mask.shape):
        raise ValueError("Stress evaluation arrays have mismatched shapes")
    for label, array in (("ct", ct), ("prediction", prediction), ("range", ranges), ("mask", mask)):
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {label}; the evaluation support must not shrink silently")
    valid = mask != 0
    regions = {"full": valid, "low_ct_lt_minus200": valid & (ct < -200),
               "soft_minus200_to_lt200": valid & (ct >= -200) & (ct < 200),
               "bone_200_to_lt500": valid & (ct >= 200) & (ct < 500),
               "dense_ge500": valid & (ct >= 500), "bone_ge200": valid & (ct >= 200)}
    result = {}
    for label, region in regions.items():
        delta = prediction[region].astype(np.float64) - ct[region].astype(np.float64)
        result[f"{label}_n"] = int(delta.size)
        result[f"{label}_mae_hu"] = float(np.mean(np.abs(delta))) if delta.size else None
        result[f"{label}_bias_hu"] = float(np.mean(delta)) if delta.size else None
    score = ranges[valid]
    result["p95_range_hu"] = float(np.percentile(score, 95)) if score.size else None
    result["mean_range_hu"] = float(np.mean(score, dtype=np.float64)) if score.size else None
    return result


def write_rows(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def paired_contrasts(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["case_id"], {})[row["condition"]] = row
    result = []
    for case_id, arms in grouped.items():
        comparisons = [("background_only", [(1, "background_zero"), (-1, "baseline")])]
        comparisons.extend((f"noise_{sigma}_vs_baseline", [(1, f"noise_{sigma}"), (-1, "baseline")])
                           for sigma in ("0.03", "0.06"))
        for label in ("blur", "downup"):
            comparisons.extend([
                (f"{label}_filter_total", [(1, f"{label}_filter_only"), (-1, "baseline")]),
                (f"{label}_filter_with_outside_fixed", [(1, f"{label}_filter_restore_background"), (-1, "baseline")]),
                (f"{label}_added_zero_after_filter", [(1, f"{label}_filter_then_zero"), (-1, f"{label}_filter_only")]),
                (f"{label}_filter_effect_with_zero_background", [(1, f"{label}_filter_then_zero"), (-1, "background_zero")]),
                (f"{label}_historical_mixed_background_contrast", [(1, f"{label}_filter_then_zero"), (-1, f"{label}_filter_only"),
                                                      (-1, "background_zero"), (1, "baseline")]),
                (f"{label}_zero_vs_original_background_with_filter", [(1, f"{label}_filter_then_zero"), (-1, f"{label}_filter_restore_background")]),
                (f"{label}_filter_zero_interaction_fixed_background_levels", [(1, f"{label}_filter_then_zero"), (-1, f"{label}_filter_restore_background"),
                                                      (-1, "background_zero"), (1, "baseline")]),
                (f"{label}_outside_filtering_with_inside_fixed", [(1, f"{label}_filter_only"), (-1, f"{label}_filter_restore_background")]),
            ])
        metric_names = [k for k in next(iter(arms.values())) if k.endswith("_mae_hu") or k in ("p95_range_hu", "mean_range_hu")]
        for name, terms in comparisons:
            if not all(arm in arms for _, arm in terms):
                continue
            row = {"case_id": case_id, "center": next(iter(arms.values()))["center"], "contrast": name}
            for metric in metric_names:
                vals = [(sign, arms[arm][metric]) for sign, arm in terms]
                row["delta_"+metric] = sum(sign*value for sign, value in vals) if all(value is not None for _, value in vals) else None
            result.append(row)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--source-dir", type=Path, default=Path(__file__).parent / "vendor/headless")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--prepare-inputs-only", action="store_true", help="No inference; input differences are not study outcomes")
    args = ap.parse_args(argv)
    if args.threads < 1:
        ap.error("--threads must be >=1")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("--out must be new or empty")
    cases = list(csv.DictReader(args.cases_csv.open(newline="", encoding="utf-8-sig")))
    if not cases or len({r["case_id"] for r in cases}) != len(cases):
        ap.error("Missing cases or duplicate case IDs")
    session = po = None
    if not args.prepare_inputs_only:
        if args.model is None:
            ap.error("--model is required for actual inference")
        require_model(args.model)
        sys.path.insert(0, str(args.source_dir.resolve()))
        try:
            import pilot_official as po
            import onnxruntime as ort
        except ImportError as e:
            raise SystemExit(f"Missing runtime dependency: {e}; see requirements-inference.txt")
        options = ort.SessionOptions()
        options.intra_op_num_threads = args.threads; options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    args.out.mkdir(parents=True, exist_ok=True)
    run = {"analysis_version": ANALYSIS_VERSION, "environment": environment(), "cases_csv_sha256": sha256(args.cases_csv),
           "model_sha256": MODEL_SHA256 if session is not None else None, "prepare_inputs_only": args.prepare_inputs_only,
           "interpretation": "Technical model-space stress analysis; numerical upstream parity must be separately adjudicated before manuscript use",
           "mask_policy": "Unchanged float mask in every arm; inference activates exact-one slices and sets only exact-zero background",
           "roi_policy": "Disjoint CT groups; -200 belongs to soft, 200 to bone; bone_ge200 additionally reported as combined endpoint",
           "source_files_sha256": {n: sha256(args.source_dir/n) for n in ("pilot.py", "pilot_area.py", "pilot_official.py")}
                                      if session is not None else None,
           "cases": [], "status": "incomplete"}
    write_json(args.out/"run_manifest.json", run)
    rows = []
    for case in cases:
        source = Path(case["npz_path"])
        if not source.is_absolute(): source = args.cases_csv.parent/source
        source = source.resolve()
        manifest_path = source.parent/"manifest.json"
        m = json.loads(manifest_path.read_text())
        if m.get("status") != "complete_trace_no_parity_claim" or m.get("case_id") != case["case_id"]:
            raise ValueError(f"Input trace provenance incomplete or case mismatch: {source}")
        source_hash = sha256(source)
        if source_hash != m.get("case_npz", {}).get("sha256") or m.get("model_sha256") != MODEL_SHA256:
            raise ValueError(f"Input NPZ provenance/hash mismatch: {source}")
        with np.load(source, allow_pickle=False) as z:
            base, ct, mask = [np.asarray(z[k], dtype=np.float32) for k in ("mr", "ct", "mask")]
        require_model_arrays(base, mask)
        if base.shape != (256, 256, 256) or ct.shape != base.shape or not np.isfinite(ct).all():
            raise ValueError("Real study inputs must be finite matched 256-cube arrays")
        case_dir = args.out/case["case_id"]
        case_dir.mkdir()
        record = {"case_id": case["case_id"], "center": case["center"], "source_npz": str(source),
                  "source_npz_sha256": source_hash, "source_manifest_sha256": sha256(manifest_path), "conditions": []}
        baseline_counts = None
        for name, changed, spec in condition_arrays(base, mask, case["case_id"]):
            difference = input_difference(base, changed, mask)
            path = case_dir/f"{name}.npz"
            if args.prepare_inputs_only:
                np.savez_compressed(path, mr=changed)
                record["conditions"].append({"condition": name, "specification": spec, "input_difference": difference,
                                             "file": path.name, "sha256": sha256(path), "inference_performed": False})
            else:
                start = time.perf_counter()
                planes, timing = po.infer_planes_official(session, changed, mask)
                for plane_name, plane in planes.items():
                    if plane.shape != ct.shape or not np.isfinite(plane).all():
                        raise ValueError(f"{case['case_id']}/{name}/{plane_name}: invalid model output")
                if name == "baseline":
                    comparisons = {}
                    with np.load(source, allow_pickle=False) as original:
                        for plane_name, plane in planes.items():
                            saved = original[plane_name]
                            diff = np.abs(plane.astype(np.float64) - saved.astype(np.float64))
                            comparisons[plane_name] = {"n_changed": int(np.count_nonzero(diff)),
                                "mean_abs_difference_hu": float(diff.mean()), "max_abs_difference_hu": float(diff.max())}
                    record["baseline_vs_source_planes"] = comparisons
                    write_json(case_dir/"conditions_manifest.json", record)
                stack = np.stack([planes[f"plane{a}"] for a in range(3)])
                fused = np.median(stack, axis=0).astype(np.float32)
                ranges = np.ptp(stack, axis=0).astype(np.float32)
                mad = np.median(np.abs(stack-fused), axis=0).astype(np.float32)
                fused[mask == 0] = -1024.0; ranges[mask == 0] = 0; mad[mask == 0] = 0
                np.savez_compressed(path, mr=changed, **planes, median_fusion=fused, crossplane_range=ranges, crossplane_mad=mad)
                row = {"case_id": case["case_id"], "center": case["center"], "condition": name,
                       **metrics(ct, fused, ranges, mask), "inference_seconds": sum(timing.values())}
                counts = {key: value for key, value in row.items() if key.endswith("_n")}
                if name == "baseline":
                    baseline_counts = counts
                elif counts != baseline_counts:
                    raise ValueError(f"{case['case_id']}/{name}: changed regional evaluation voxel counts")
                rows.append(row)
                record["conditions"].append({"condition": name, "specification": spec, "input_difference": difference,
                                             "file": path.name, "sha256": sha256(path), "inference_performed": True,
                                             "inference_by_plane_seconds": timing, "elapsed_including_export_seconds": time.perf_counter()-start})
                write_rows(args.out/"stress_case_condition.csv", rows)
                write_rows(args.out/"paired_contrasts.csv", paired_contrasts(rows))
            write_json(case_dir/"conditions_manifest.json", record)
            print(f"{case['case_id']}: {name} complete; inference={not args.prepare_inputs_only}", flush=True)
        run["cases"].append({"case_id": case["case_id"], "conditions_manifest_sha256": sha256(case_dir/"conditions_manifest.json")})
        write_json(args.out/"run_manifest.json", run)
    run["status"] = "complete_input_perturbations_no_inference" if args.prepare_inputs_only else "complete_technical_reanalysis_pending_parity_and_scientific_review"
    write_json(args.out/"run_manifest.json", run)


if __name__ == "__main__":
    main()
