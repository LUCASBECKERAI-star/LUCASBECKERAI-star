#!/usr/bin/env python3
"""Read-only native image/header and center-crop audit; never resamples images.

Equal grids are metadata agreement, not proof of anatomical registration.
Crop loss describes the supplied mask under an explicit crop, not corrected
performance or an instruction to change the evaluation mask.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from regionalqa.regional_qa import clean_json, sha256

VERSION = "native-geometry-readonly-20261208-v1"
GRID_ATOL = 1e-5
CROP_TARGET_ZYX = (328, 256, 328)


def affine_ras_from_itk(geometry):
    affine = np.eye(4)
    affine[:3, :3] = np.asarray(geometry["direction_lps"]).reshape(3, 3) @ np.diag(geometry["spacing_xyz_mm"])
    affine[:3, 3] = geometry["origin_lps_mm"]
    return np.diag([-1., -1., 1., 1.]) @ affine


def compare_grids(first, second, atol=GRID_ATOL):
    keys = [("spacing_xyz_mm", "spacing_max_abs_difference_mm"),
            ("origin_lps_mm", "origin_max_abs_difference_mm"),
            ("direction_lps", "direction_max_abs_difference")]
    result = {"size_equal": first["size_xyz"] == second["size_xyz"]}
    equal = result["size_equal"]
    for key, name in keys:
        a, b = np.asarray(first[key]), np.asarray(second[key])
        result[name] = float(np.max(np.abs(a - b)))
        equal = equal and np.allclose(a, b, atol=atol, rtol=0)
    result["grid_metadata_equal"] = bool(equal)
    result["absolute_tolerance"] = atol
    result["relative_tolerance"] = 0
    result["registration_proven"] = False
    return result


def nifti_header_facts(path, sitk_geometry):
    import nibabel as nib
    image = nib.load(str(path))
    if not hasattr(image, "get_qform") or not hasattr(image, "get_sform"):
        return {"status": "not_nifti_qform_sform_format"}
    q, qcode = image.get_qform(coded=True)
    s, scode = image.get_sform(coded=True)
    space_unit, time_unit = image.header.get_xyzt_units()
    factor = {"mm": 1., "meter": 1000., "micron": .001}.get(space_unit)
    conflict = bool(q is not None and s is not None and not np.allclose(q, s, atol=GRID_ATOL, rtol=0))
    result = {"status": "read", "nibabel_shape_xyz": list(image.shape),
              "spatial_units": space_unit, "time_units": time_unit,
              "qform_code": int(qcode), "sform_code": int(scode),
              "qform_ras_in_header_units": None if q is None else q.tolist(),
              "sform_ras_in_header_units": None if s is None else s.tolist(),
              "qform_sform_conflict": conflict,
              "qform_sform_max_abs_element_difference_header_units": float(np.max(np.abs(q - s))) if q is not None and s is not None else None,
              "selected_affine_ras_in_header_units": image.affine.tolist(),
              "selected_orientation_codes_ras": list(nib.aff2axcodes(image.affine)),
              "itk_comparison": "not_computed_unknown_spatial_units"}
    if factor is not None:
        selected_mm = image.affine.copy()
        selected_mm[:3, :] *= factor
        itk_mm = affine_ras_from_itk(sitk_geometry)
        result.update({"itk_comparison": "known_units_converted_to_mm",
                       "nibabel_selected_vs_itk_ras_affine_equal": bool(np.allclose(selected_mm, itk_mm, atol=GRID_ATOL, rtol=0)),
                       "nibabel_selected_vs_itk_max_abs_affine_element_difference_mm": float(np.max(np.abs(selected_mm - itk_mm)))})
    return result


def image_facts(path):
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    if reader.GetDimension() != 3 or reader.GetNumberOfComponents() != 1:
        raise ValueError("A native scalar 3D image is required")
    geometry = {"size_xyz": list(reader.GetSize()), "spacing_xyz_mm": list(reader.GetSpacing()),
                "origin_lps_mm": list(reader.GetOrigin()), "direction_lps": list(reader.GetDirection())}
    for key in ("spacing_xyz_mm", "origin_lps_mm", "direction_lps"):
        if not np.isfinite(geometry[key]).all():
            raise ValueError(f"Nonfinite native geometry: {key}")
    if np.any(np.asarray(geometry["spacing_xyz_mm"]) <= 0):
        raise ValueError("Nonpositive image spacing")
    direction = np.asarray(geometry["direction_lps"]).reshape(3, 3)
    result = {"path": str(Path(path).resolve()), "sha256": sha256(path), "geometry": geometry,
              "pixel_type_id": int(reader.GetPixelID()),
              "direction_determinant": float(np.linalg.det(direction)),
              "direction_orthonormal_max_abs_residual": float(np.max(np.abs(direction.T @ direction - np.eye(3)))),
              "itk_affine_ras_mm": affine_ras_from_itk(geometry).tolist()}
    result["nifti_header"] = nifti_header_facts(path, geometry)
    return result


def crop_mask_loss(mask_zyx, crop_start, crop_shape):
    if mask_zyx.ndim != 3 or not np.isfinite(mask_zyx).all() or np.any(mask_zyx < 0) or np.any(mask_zyx > 1):
        raise ValueError("Native mask must be finite scalar 3D values in [0,1]")
    if len(crop_start) != 3 or len(crop_shape) != 3:
        raise ValueError("Three crop indices and dimensions required in z,y,x order")
    if any(int(v) != v for v in [*crop_start, *crop_shape]):
        raise ValueError("Crop indices and dimensions must be integers")
    crop_start, crop_shape = tuple(map(int, crop_start)), tuple(map(int, crop_shape))
    if any(s < 0 or n < 1 or s + n > full for s, n, full in zip(crop_start, crop_shape, mask_zyx.shape)):
        raise ValueError("Crop exceeds native mask grid")
    support = mask_zyx != 0
    total = int(support.sum())
    if total == 0:
        raise ValueError("Empty native mask")
    slices = tuple(slice(s, s + n) for s, n in zip(crop_start, crop_shape))
    kept = int(support[slices].sum())
    weight_total = float(np.sum(mask_zyx, dtype=np.float64))
    weight_kept = float(np.sum(mask_zyx[slices], dtype=np.float64))
    return {"native_shape_zyx": list(mask_zyx.shape), "crop_start_zyx": list(crop_start),
            "crop_shape_zyx": list(crop_shape), "mask_support_before": total, "mask_support_retained": kept,
            "mask_support_dropped": total - kept, "crop_dropped_mask_fraction": (total - kept) / total,
            "mask_weight_before": weight_total, "mask_weight_retained": weight_kept,
            "crop_dropped_mask_weight_fraction": (weight_total - weight_kept) / weight_total,
            "native_mask_fractional_voxels": int(np.count_nonzero((mask_zyx > 0) & (mask_zyx < 1))),
            "stage": "native center crop before resize/pad; no mask modifications"}


def load_native_manifest(path):
    path = Path(path).resolve()
    table = pd.read_csv(path, dtype={"case_id": str, "center": str})
    required = {"case_id", "center", "mr_path", "ct_path", "mask_path"}
    if not required.issubset(table.columns) or not len(table):
        raise ValueError("Manifest requires case_id,center,mr_path,ct_path,mask_path and at least one case")
    for col in required:
        if table[col].isna().any():
            raise ValueError(f"Missing manifest values: {col}")
        table[col] = table[col].astype(str).str.strip()
        if table[col].eq("").any():
            raise ValueError(f"Empty manifest values: {col}")
    if table.case_id.duplicated().any():
        raise ValueError("Duplicate case IDs")
    for col in ("mr_path", "ct_path", "mask_path", "transform_json"):
        if col not in table:
            continue
        def resolve(value):
            if pd.isna(value) or not str(value).strip():
                return None
            p = Path(value)
            return (path.parent / p).resolve() if not p.is_absolute() else p
        table[col] = table[col].map(resolve)
        if col != "transform_json" and table[col].duplicated().any():
            raise ValueError(f"Different case IDs reuse one source file: {col}")
    return table


def run(manifest, out):
    import SimpleITK as sitk
    import nibabel as nib
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    table = load_native_manifest(manifest)
    details, image_rows, grid_rows, crop_rows, statuses = [], [], [], [], []
    for case in table.to_dict("records"):
        common = {"case_id": case["case_id"], "center": case["center"]}
        try:
            facts = {name: image_facts(case[f"{name}_path"]) for name in ("mr", "ct", "mask")}
            for name, fact in facts.items():
                geometry, header = fact["geometry"], fact["nifti_header"]
                image_rows.append({**common, "modality": name, "path": fact["path"], "sha256": fact["sha256"],
                                   "size_xyz": json.dumps(geometry["size_xyz"]),
                                   "spacing_xyz_mm": json.dumps(geometry["spacing_xyz_mm"]),
                                   "origin_lps_mm": json.dumps(geometry["origin_lps_mm"]),
                                   "direction_lps": json.dumps(geometry["direction_lps"]),
                                   "qform_code": header.get("qform_code"), "sform_code": header.get("sform_code"),
                                   "qform_sform_conflict": header.get("qform_sform_conflict"),
                                   "nibabel_selected_vs_itk_ras_affine_equal": header.get("nibabel_selected_vs_itk_ras_affine_equal")})
            comparisons = {}
            for first, second in [("mr", "ct"), ("mr", "mask"), ("ct", "mask")]:
                comparison = compare_grids(facts[first]["geometry"], facts[second]["geometry"])
                comparisons[f"{first}_vs_{second}"] = comparison
                grid_rows.append({**common, "pair": f"{first}_vs_{second}", **comparison})
            crop = {**common, "crop_status": "not_computed_mask_mri_grid_mismatch"}
            if comparisons["mr_vs_mask"]["grid_metadata_equal"]:
                mask = sitk.GetArrayFromImage(sitk.ReadImage(str(case["mask_path"])))
                if case.get("transform_json") is not None:
                    source = Path(case["transform_json"])
                    data = json.loads(source.read_text())
                    transform = data.get("array_transform", data)
                    if tuple(transform["original_shape"]) != tuple(mask.shape):
                        raise ValueError("Recorded transform original shape does not match native mask")
                    start, shape = transform["crop_start"], transform["crop_shape"]
                    crop_source = "recorded_transform"
                    crop["transform_sha256"] = sha256(source)
                else:
                    shape = tuple(min(a, b) for a, b in zip(mask.shape, CROP_TARGET_ZYX))
                    start = tuple((a - b) // 2 for a, b in zip(mask.shape, shape))
                    crop_source = "declared_archived_center_crop_rule_not_observed_trace"
                crop.update({"crop_status": "computed", "crop_source": crop_source,
                             **crop_mask_loss(mask, start, shape)})
            crop_rows.append(crop)
            details.append({**common, "images": facts, "grid_comparisons": comparisons, "crop_audit": crop})
            warnings = []
            if not all(c["grid_metadata_equal"] for c in comparisons.values()): warnings.append("native_grids_differ")
            if any(f["nifti_header"].get("qform_sform_conflict") for f in facts.values()): warnings.append("qform_sform_conflict")
            if any(f["nifti_header"].get("nibabel_selected_vs_itk_ras_affine_equal") is False for f in facts.values()): warnings.append("reader_affine_disagreement")
            if crop.get("crop_dropped_mask_fraction", 0) > 0: warnings.append("declared_crop_excludes_mask_voxels")
            statuses.append({**common, "status": "audited_with_flags" if warnings else "audited", "flags": ";".join(warnings), "failure": ""})
        except Exception as exc:
            statuses.append({**common, "status": "failed", "flags": "", "failure": f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(image_rows).to_csv(out / "native_image_headers.csv", index=False)
    pd.DataFrame(grid_rows).to_csv(out / "native_grid_comparisons.csv", index=False)
    pd.DataFrame(crop_rows).to_csv(out / "native_crop_mask_loss.csv", index=False)
    pd.DataFrame(statuses).to_csv(out / "case_status.csv", index=False)
    (out / "native_geometry_details.json").write_text(json.dumps(clean_json(details), indent=2, allow_nan=False) + "\n")
    report = {"analysis_version": VERSION, "status": "COMPLETE_METADATA_AUDIT" if all(s["status"] != "failed" for s in statuses) else "INCOMPLETE_FAILED_CASES",
              "n_expected": len(table), "n_audited": len(details), "n_flagged": sum(s["status"] == "audited_with_flags" for s in statuses),
              "manifest_sha256": sha256(manifest), "script_sha256": sha256(__file__), "python": sys.version,
              "SimpleITK": sitk.Version_VersionString(), "nibabel": nib.__version__, "numpy": np.__version__,
              "scope": "Read-only metadata/crop audit. No registration accuracy, inverse-geometry or clinical-equivalence validation.",
              "mask_policy": "No resampling, replacement, erosion, or masking changes. Crop loss reported only on aligned supplied native mask.",
              "coordinate_note": "SimpleITK LPS in millimeters; NIfTI RAS in stated header units. Unknown units are not silently assumed to be mm.",
              "crop_note": "Without transform_json, crop is calculated from archived center-crop rule (328,256,328) in native array z,y,x; not claimed as an observed trace."}
    (out / "provenance.json").write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.manifest, args.out)
    print(json.dumps({key: report[key] for key in ("status", "n_expected", "n_audited", "n_flagged")}))
    if report["status"] != "COMPLETE_METADATA_AUDIT": raise SystemExit(2)


if __name__ == "__main__":
    main()
