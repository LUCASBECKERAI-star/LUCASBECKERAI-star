#!/usr/bin/env python3
"""Evaluate all three Amendment-04 variants on one unchanged CT/evaluation ROI.

This never substitutes the automatic inference mask for the original evaluation
mask. The background-only control is constructed without looking at CT. These
are descriptive model-space comparisons, not clinical or independent validation.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import numpy as np
from audit_common import MODEL_SHA256, sha256, write_json
from compare_stages import load_manifest, load_stage
from run_stress import metrics, write_rows

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'slicer_cpu_runner'))
from compare_archived_stages import ArchivedTrace
sys.path.insert(0, str(HERE.parent / 'regionalqa'))
from regional_qa import runtime_features, clean_json


def background_only_planes(planes, auto_mask):
    """CT-free deterministic output support rule; never re-infers or resamples."""
    arrays = np.asarray(planes)
    mask = np.asarray(auto_mask)
    if arrays.shape != (3,) + mask.shape or mask.ndim != 3:
        raise ValueError('Mismatched three-plane or auto-mask shape')
    if not np.isfinite(arrays).all() or not np.isfinite(mask).all():
        raise ValueError('Non-finite model outputs or auto mask')
    if np.min(mask) < 0 or np.max(mask) > 1 or not np.any(mask != 0):
        raise ValueError('Auto mask must be nonempty and in [0,1]')
    changed = np.array(arrays, dtype=np.float32, copy=True)
    changed[:, mask == 0] = -1024.0
    return changed


def evaluate_arrays(ct, evaluation_mask, baseline_planes, auto_planes, auto_mask):
    """Array evaluator used by real-data CLI and explicitly labeled software tests."""
    ct, fixed_mask = np.asarray(ct), np.asarray(evaluation_mask)
    baseline, auto = np.asarray(baseline_planes), np.asarray(auto_planes)
    if ct.ndim != 3 or fixed_mask.shape != ct.shape or auto_mask.shape != ct.shape:
        raise ValueError('Reference CT and masks must have the same model-space shape')
    if baseline.shape != (3,) + ct.shape or auto.shape != baseline.shape:
        raise ValueError('All planes must retain the exact reference grid')
    for label, array in [('ct', ct), ('evaluation mask', fixed_mask), ('baseline', baseline),
                         ('automask outputs', auto), ('automatic mask', auto_mask)]:
        if not np.isfinite(array).all():
            raise ValueError(f'Non-finite {label}; evaluation support must not shrink')
    if fixed_mask.min() < 0 or fixed_mask.max() > 1 or not np.any(fixed_mask != 0):
        raise ValueError('Original evaluation mask must be nonempty and in [0,1]')
    control = background_only_planes(baseline, auto_mask)
    support = fixed_mask != 0
    variants = [('supplied_mask_baseline', baseline), ('original_MRI_automask_inference', auto),
                ('background_only_mechanistic_control', control)]
    rows = []
    counts = None
    for label, planes in variants:
        fused = np.median(planes, axis=0).astype(np.float32)
        ranges = np.ptp(planes, axis=0).astype(np.float32)
        row = {'variant': label, **metrics(ct, fused, ranges, fixed_mask)}
        these_counts = {k: v for k, v in row.items() if k.endswith('_n')}
        if counts is None:
            counts = these_counts
        elif these_counts != counts:
            raise AssertionError('The primary evaluation ROI changed across variants')
        true_bone, predicted_bone = support & (ct >= 200), support & (fused >= 200)
        denominator = int(true_bone.sum() + predicted_bone.sum())
        row['bone_ge200_dice_same_evaluation_roi'] = float(2 * np.count_nonzero(true_bone & predicted_bone) / denominator) if denominator else None
        row['predicted_bone_ge200_n'] = int(predicted_bone.sum())
        # Identical feature definitions and identical outer evaluation mask for
        # every variant. Predicted tissue subregions may differ as prescribed.
        row.update({'qa_' + k: v for k, v in runtime_features(planes, fixed_mask).items()})
        regions = {'low_ct_lt_minus200': support & (ct < -200),
                   'soft_minus200_to_lt200': support & (ct >= -200) & (ct < 200),
                   'bone_200_to_lt500': support & (ct >= 200) & (ct < 500),
                   'dense_ge500': support & (ct >= 500), 'bone_ge200': true_bone}
        for region_name, region in regions.items():
            values = ranges[region]
            row[region_name + '_mean_range_hu'] = float(np.mean(values, dtype=np.float64)) if values.size else None
            row[region_name + '_p95_range_hu'] = float(np.percentile(values, 95)) if values.size else None
        rows.append(row)
    excluded = support & (auto_mask == 0)
    regions = {'full': support, 'low_ct_lt_minus200': support & (ct < -200),
               'soft_minus200_to_lt200': support & (ct >= -200) & (ct < 200),
               'bone_200_to_lt500': support & (ct >= 200) & (ct < 500),
               'dense_ge500': support & (ct >= 500), 'bone_ge200': support & (ct >= 200)}
    exclusion = {}
    for name, region in regions.items():
        n = int(region.sum()); lost = int(np.count_nonzero(region & excluded))
        exclusion[name] = {'unchanged_evaluation_voxels': n, 'excluded_by_auto_mask_voxels': lost,
                           'excluded_fraction': lost / n if n else None}
    auto_support = auto_mask != 0
    intersections = {'original_evaluation_nonzero_voxels': int(support.sum()),
                     'auto_nonzero_voxels': int(auto_support.sum()),
                     'intersection_voxels': int(np.count_nonzero(support & auto_support)),
                     'auto_only_outside_evaluation_voxels': int(np.count_nonzero(auto_support & ~support)),
                     'original_evaluation_only_voxels': int(excluded.sum())}
    contrasts = []
    for row in rows[1:]:
        contrast = {'comparison': row['variant'] + '_minus_supplied_mask_baseline'}
        for key, value in row.items():
            if key != 'variant' and not key.endswith('_n'):
                base_value = rows[0][key]
                contrast['delta_' + key] = value - base_value if value is not None and base_value is not None else None
        contrasts.append(contrast)
    return clean_json({'variants': rows, 'paired_descriptive_differences': contrasts,
                       'mask_exclusion_on_unchanged_evaluation_roi': exclusion,
                       'mask_intersections': intersections,
                       'all_variants_have_identical_primary_roi_counts': True}), control


def open_trace(path, expected_sha, stack):
    path = Path(path).resolve()
    if path.is_file():
        archive = ArchivedTrace(path, expected_sha, stack)
        manifest_path = archive.directory / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        app = json.loads(archive.z.read('case_trace/application_result.json'))
        return manifest, lambda name: archive.load(manifest, name), sha256(manifest_path), app
    manifest_path = path / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    app = json.loads((path.parent / 'application_result.json').read_text())
    return manifest, lambda name: load_stage(path, manifest, name), sha256(manifest_path), app


def run(reference_dir, baseline_path, auto_path, out, baseline_sha=None, auto_sha=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output directory must be new or empty')
    reference_dir = Path(reference_dir).resolve()
    reference = load_manifest(reference_dir)
    with ExitStack() as stack:
        baseline, read_baseline, baseline_manifest_sha, baseline_app = open_trace(baseline_path, baseline_sha, stack)
        auto, read_auto, auto_manifest_sha, auto_app = open_trace(auto_path, auto_sha, stack)
        for app, status in [(baseline_app, 'REAL_SLICER_TRACE_COMPLETE_NO_PARITY_ADJUDICATION'),
                            (auto_app, 'REAL_SLICER_AUTOMASK_EXPLORATORY_TRACE_COMPLETE')]:
            if app.get('success') is not True or app.get('real_application') is not True or app.get('status') != status:
                raise ValueError('Missing actual successful Slicer-application completion receipt')
        if baseline.get('status') != 'complete_trace_no_parity_claim' or baseline.get('implementation') != 'upstream_slicer_instrumented':
            raise ValueError('Baseline must be a complete genuine supplied-mask Slicer trace')
        if auto.get('status') != 'complete_exploratory_automask_trace_no_clinical_claim' or auto.get('implementation') != 'upstream_slicer_automask_instrumented_exploratory':
            raise ValueError('Auto arm must be the complete original inputMask=None Slicer trace')
        if auto.get('input_mask_argument', 'MISSING') is not None:
            raise ValueError('Automatic inference did not record explicit inputMask=None')
        expected_sources = json.loads((HERE / 'vendor/upstream_manifest.json').read_text())['files_sha256']
        for m in (baseline, auto):
            if m.get('case_id') != reference['case_id'] or m.get('model_sha256') != MODEL_SHA256:
                raise ValueError('Case/checkpoint mismatch')
            if m.get('upstream_files_sha256') != expected_sources:
                raise ValueError('Reviewed original source identity mismatch')
            for key in ('mr', 'ct'):
                if not reference.get('inputs', {}).get(key, {}).get('sha256') or m['inputs'][key]['sha256'] != reference['inputs'][key]['sha256']:
                    raise ValueError(f'Different original {key} bytes')
            for key in ['mri_trace_matches_original_compose_exactly', 'mask_trace_matches_original_compose_exactly',
                        'captured_planes_reproduce_actual_upstream_median_exactly']:
                if m.get(key) is not True:
                    raise ValueError('Incomplete original transform/inference instrumentation')
        if reference.get('model_sha256') != MODEL_SHA256:
            raise ValueError('Frozen reference checkpoint identity mismatch')
        original_mask_sha = reference['inputs']['mask']['sha256']
        if baseline['inputs']['mask']['sha256'] != original_mask_sha or auto['inputs']['evaluation_mask']['sha256'] != original_mask_sha:
            raise ValueError('Original evaluation-mask bytes changed')
        calls = auto.get('actual_cli_calls', [])
        if [c['module'] for c in calls] != ['BRAINSROIAuto', 'N4ITKBiasFieldCorrection'] or any(c['status'] != 'Completed' for c in calls):
            raise ValueError('Missing actual successful BRAINSROIAuto/N4 calls')
        if calls[0]['parameters'].get('numberOfThreads') != 4 or calls[0]['parameters'].get('fillValue') != 0:
            raise ValueError('Original automatic-mask parameters changed')
        brain_params, n4_params = calls[0]['parameters'], calls[1]['parameters']
        if not brain_params.get('inputVolume') or n4_params.get('inputImageName') != brain_params['inputVolume']:
            raise ValueError('N4 and automatic masking did not use the same MRI node')
        if not brain_params.get('outputROIMaskVolume') or n4_params.get('maskImageName') != brain_params['outputROIMaskVolume']:
            raise ValueError('N4 did not use the actual automatic-mask output node')
        if not np.array_equal(read_baseline('mri_native'), read_auto('mri_native')):
            raise ValueError('Native MRI arrays changed between inference branches')
        if not np.array_equal(read_baseline('mask_native'), read_auto('evaluation_mask_native')):
            raise ValueError('Native original evaluation mask changed')
        generated_native = read_auto('mask_generated_native')
        if not np.isin(generated_native, (0, 1)).all() or not np.any(generated_native == 1):
            raise ValueError('Actual native automatic mask is not nonempty binary')
        if list(generated_native.shape) != auto['stages']['mri_native']['shape']:
            raise ValueError('Actual native automatic-mask grid differs from MRI')
        if not np.allclose(auto['generated_mask_native_ijk_to_ras'], auto['native_ijk_to_ras'], rtol=0, atol=1e-5):
            raise ValueError('Actual native automatic-mask geometry differs from MRI')
        n4_geometry = auto['actual_n4_native_geometry']
        if n4_geometry['shape_zyx'] != auto['stages']['mri_native']['shape'] or not np.allclose(n4_geometry['ijk_to_ras'], auto['native_ijk_to_ras'], rtol=0, atol=1e-5):
            raise ValueError('Actual native N4 geometry differs from MRI')
        del generated_native
        ct = load_stage(reference_dir, reference, 'ct_pad')
        fixed_mask = load_stage(reference_dir, reference, 'mask_pad')
        if not np.array_equal(read_baseline('mask_pad'), fixed_mask):
            raise ValueError('Frozen evaluation/model-space mask differs from genuine baseline')
        if ct.shape != (256, 256, 256):
            raise ValueError('Actual study evaluation requires the original 256-cube model grid')
        for name in ['mri_native', 'mri_crop', 'mri_resize', 'mri_pad', 'mri_normalized']:
            if baseline['stages'][name]['shape'] != auto['stages'][name]['shape']:
                raise ValueError('Inference grid/crop/resize changed between branches')
        baseline_planes = np.stack([read_baseline('plane' + str(i)) for i in range(3)])
        auto_planes = np.stack([read_auto('plane' + str(i)) for i in range(3)])
        for planes, read in [(baseline_planes, read_baseline), (auto_planes, read_auto)]:
            if not np.array_equal(np.median(planes, axis=0), read('median_fusion')):
                raise ValueError('Saved actual median differs from captured planes')
        auto_mask = read_auto('mask_pad')
        results, control = evaluate_arrays(ct, fixed_mask, baseline_planes, auto_planes, auto_mask)
        out.mkdir(parents=True, exist_ok=True)
        derived = out / 'background_only_mechanistic_control.npz'
        np.savez_compressed(derived, **{'plane' + str(i): control[i] for i in range(3)},
                            median_fusion=np.median(control, axis=0).astype(np.float32),
                            crossplane_range=np.ptp(control, axis=0).astype(np.float32))
        report = {'status': 'COMPLETE_EXPLORATORY_THREE_VARIANT_FIXED_ROI_COMPARISON',
                  'case_id': reference['case_id'], 'protocol': 'AMENDMENT_04_MRI_Automask_Pilot',
                  'reference_manifest_sha256': sha256(reference_dir / 'manifest.json'),
                  'baseline_manifest_sha256': baseline_manifest_sha, 'auto_manifest_sha256': auto_manifest_sha,
                  'baseline_archive_sha256': baseline_sha, 'auto_archive_sha256': auto_sha,
                  'reference_ct_stage': reference['stages']['ct_pad'],
                  'unchanged_evaluation_mask_stage': reference['stages']['mask_pad'],
                  'source_input_hashes': reference['inputs'], 'actual_auto_cli_calls': calls,
                  'derived_control_file': derived.name, 'derived_control_sha256': sha256(derived),
                  'evaluator_sha256': sha256(Path(__file__)),
                  'feature_extractor_sha256': sha256(HERE.parent / 'regionalqa/regional_qa.py'),
                  'scope': 'All three variants reported; original CT and evaluation ROI fixed. No arm selection, tuning, clinical equivalence or independent-validation claim.',
                  **results}
        write_json(out / 'automask_comparison.json', report)
        write_rows(out / 'three_variants.csv', results['variants'])
        write_rows(out / 'paired_descriptive_differences.csv', results['paired_descriptive_differences'])
        return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-dir', type=Path, required=True)
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--automask', type=Path, required=True)
    ap.add_argument('--baseline-sha256')
    ap.add_argument('--automask-sha256')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    report = run(args.reference_dir, args.baseline, args.automask, args.out,
                 args.baseline_sha256, args.automask_sha256)
    print(report['status'])


if __name__ == '__main__':
    main()
