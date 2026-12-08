#!/usr/bin/env python3
"""Export stages from the archived headless pipeline on REAL source cases.

This command does not establish parity: a separately generated Slicer trace
and a predeclared comparison policy are still required.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import numpy as np
from audit_common import (ANALYSIS_VERSION, Recorder, geometry_itk, input_files,
                          require_binary_mask, require_model, save_case_npz, sha256,
                          write_cases_csv)


def transform_stages(array, transform, background, prefix, recorder, base):
    slices = tuple(slice(s, s+n) for s, n in zip(transform.crop_start, transform.crop_shape))
    crop = recorder.save(prefix + "_crop", array[slices])
    resized = recorder.save(prefix + "_resize", base.resize_array(crop, transform.resized_shape, 1))
    padded = recorder.save(prefix + "_pad", np.pad(resized, tuple(zip(transform.pad_before, transform.pad_after)),
                                                  mode="constant", constant_values=background))
    original = base.to_cube(array, transform, 1, background)
    if not np.array_equal(padded, original):
        raise RuntimeError("Instrumented transform differs from archived to_cube")
    return padded


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="Parent of case_id/{mr,ct,mask}.nii.gz")
    ap.add_argument("--case-ids", nargs="+", required=True, help="Explicit cases; no implicit cohort selection")
    ap.add_argument("--source-dir", type=Path, default=Path(__file__).parent / "vendor/headless")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="New output directory")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args(argv)
    if args.threads < 1:
        ap.error("--threads must be >=1")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("--out must be new or empty")
    if len(set(args.case_ids)) != len(args.case_ids):
        ap.error("Duplicate case IDs")
    actual_model_hash = require_model(args.model)
    sys.path.insert(0, str(args.source_dir.resolve()))
    try:
        import SimpleITK as sitk
        import onnxruntime as ort
        import onnx
        import pilot_official as po
    except ImportError as e:
        raise SystemExit(f"Missing scientific runtime dependency: {e}. See requirements-inference.txt")
    base = po.pa._pilot
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    onnx.checker.check_model(onnx.load(str(args.model)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), sess_options=options, providers=["CPUExecutionProvider"])
    source_hashes = {n: sha256(args.source_dir / n) for n in ("pilot.py", "pilot_area.py", "pilot_official.py")}
    args.out.mkdir(parents=True, exist_ok=True)
    table = []
    for case_id in args.case_ids:
        case_dir = args.data / case_id
        if case_dir.resolve().parent != args.data.resolve():
            raise ValueError("Invalid case ID")
        images = {n: sitk.ReadImage(str(case_dir / f"{n}.nii.gz")) for n in ("mr", "ct", "mask")}
        native_geometry = {n: geometry_itk(im) for n, im in images.items()}
        mr, ct, mask = images["mr"], images["ct"], images["mask"]
        # Slicer explicit-mask preprocessing does not perform mask registration.
        # Refuse a different grid rather than compare two different input pipelines.
        if not base.same_geometry(mask, mr):
            raise ValueError(f"{case_id}: mask and MRI grids differ; prepare identical aligned inputs before parity")
        require_binary_mask(sitk.GetArrayFromImage(mask))
        recorder = Recorder(args.out / case_id, {
            "case_id": case_id, "center": case_id[2] if len(case_id) > 2 else "unknown",
            "implementation": "archived_headless_instrumented", "inputs": input_files(case_dir),
            "model_sha256": actual_model_hash, "source_files_sha256": source_hashes,
            "native_geometry": native_geometry, "model_space_geometry": "array-only; no patient affine assigned",
            "n4_threads": args.threads, "ort_intra_op_threads": args.threads, "ort_inter_op_threads": 1,
            "providers": session.get_providers(), "claim_scope": "technical_trace_not_parity_adjudication",
        })
        recorder.save("mri_native", sitk.GetArrayFromImage(mr), "native_array_zyx")
        mask_array = recorder.save("mask_native", sitk.GetArrayFromImage(mask), "native_array_zyx")
        started = time.perf_counter()
        corrected = base.n4_correct(mr, mask)
        recorder.metadata["n4_seconds"] = time.perf_counter() - started
        mri_n4 = recorder.save("mri_n4", sitk.GetArrayFromImage(corrected), "native_array_zyx")
        transform = base.make_transform(mri_n4.shape)
        recorder.metadata["array_transform"] = asdict(transform)
        padded = transform_stages(mri_n4, transform, 0.0, "mri", recorder, base)
        mri_cube = recorder.save("mri_normalized", base.normalize_mri(padded))
        mask_cube = transform_stages(mask_array, transform, 0.0, "mask", recorder, base)
        if not base.same_geometry(ct, mr):
            ct = base.resample_to_reference(ct, mr, False, -1024.0)
            recorder.metadata["ct_resampled_to_mri"] = True
        else:
            recorder.metadata["ct_resampled_to_mri"] = False
        ct_array = recorder.save("ct_aligned_native", sitk.GetArrayFromImage(ct), "native_array_zyx")
        ct_cube = transform_stages(ct_array, transform, -1024.0, "ct", recorder, base)
        recorder.metadata["mask_fractional_voxels"] = int(np.count_nonzero((mask_cube > 0) & (mask_cube < 1)))
        recorder.metadata["slice_activation_counts"] = [int(sum(np.any(np.take(mask_cube, i, axis=a) == 1)
                                                                  for i in range(mask_cube.shape[a]))) for a in range(3)]
        planes, timing = po.infer_planes_official(session, mri_cube, mask_cube)
        for label, arr in planes.items():
            recorder.save(label, arr)
        stack = np.stack([planes[f"plane{a}"] for a in range(3)])
        fused = np.median(stack, axis=0).astype(np.float32)
        fused[mask_cube == 0] = -1024.0
        recorder.save("median_fusion", fused)
        ranges = np.ptp(stack, axis=0).astype(np.float32)
        ranges[mask_cube == 0] = 0
        recorder.save("crossplane_range", ranges)
        recorder.metadata["inference_seconds_by_plane"] = timing
        output_npz = recorder.path / "case_modelspace.npz"
        save_case_npz(output_npz, ct_cube, mri_cube, mask_cube, planes)
        recorder.metadata["case_npz"] = {"path": output_npz.name, "sha256": sha256(output_npz),
                                         "bytes": output_npz.stat().st_size}
        recorder.flush("complete_trace_no_parity_claim")
        table.append({"case_id": case_id, "center": recorder.metadata["center"],
                      "npz_path": str(output_npz.resolve())})
        write_cases_csv(args.out / "cases.csv", table)
        print(f"Completed REAL source-case trace: {case_id}", flush=True)


if __name__ == "__main__":
    main()
