#!/usr/bin/env python3
"""Standard-library gate for the observed complete real A001 automatic-mask run.

No CT outcome, error magnitude, favorable-result threshold or scientific PASS
is used to authorize the four prespecified technical controls.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile
from verify_job_inputs import MODEL_SHA256, PINS, sha256

REQUIRED = ['mri_native', 'evaluation_mask_native', 'mask_generated_native', 'mri_n4',
            'mri_crop', 'mri_resize', 'mri_pad', 'mri_normalized', 'mask_crop', 'mask_resize',
            'mask_pad', 'raw_plane0', 'raw_plane1', 'raw_plane2',
            'raw_median_before_background_rule', 'plane0', 'plane1', 'plane2',
            'median_fusion', 'crossplane_range']


def header(path):
    with (path if hasattr(path, 'read') else Path(path).open('rb')) as f:
        if f.read(6) != b'\x93NUMPY':
            raise ValueError('Not an NPY file')
        version = f.read(2)
        if version not in (b'\x01\x00', b'\x02\x00'):
            raise ValueError('Unreviewed NPY format')
        size = struct.unpack('<H' if version == b'\x01\x00' else '<I', f.read(2 if version == b'\x01\x00' else 4))[0]
        if size > 1024 * 1024:
            raise ValueError('Unexpected NPY header size')
        return ast.literal_eval(f.read(size).decode('latin1'))


def same_matrix(a, b):
    return (len(a) == len(b) == 4 and all(len(x) == len(y) == 4 for x, y in zip(a, b))
            and all(math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 1e-5
                    for ar, br in zip(a, b) for x, y in zip(ar, br)))


def _verify(root, run_id, commit, archive=None):
    root = Path(root).resolve()
    def open_member(relative):
        return archive.open(relative) if archive is not None else (root / relative).open('rb')
    def read_member(relative):
        with open_member(relative) as f:
            return f.read()
    def member_sha(relative):
        h = hashlib.sha256()
        with open_member(relative) as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    if archive is not None and len(set(archive.namelist())) != len(archive.namelist()):
        raise ValueError('Duplicate archive member paths')
    job = json.loads(read_member('job_provenance.json'))
    if str(job.get('run_id')) != str(run_id) or job.get('commit') != commit:
        raise ValueError('Wrong actual automatic-mask A001 job provenance')
    checked = {}
    for line in read_member('SHA256SUMS.txt').decode().splitlines():
        expected, relative = line.split('  ', 1)
        p = (root / relative).resolve()
        if not p.is_relative_to(root) or relative in checked:
            raise ValueError('Unsafe or duplicate checksum path')
        actual = member_sha(relative)
        if actual != expected:
            raise ValueError('Internal file SHA256 mismatch: ' + relative)
        checked[relative] = actual
    all_files = ({i.filename for i in archive.infolist() if not i.is_dir()} if archive is not None
                 else {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}) - {'SHA256SUMS.txt'}
    if set(checked) != all_files:
        raise ValueError('Internal hash manifest does not cover every file')
    app = json.loads(read_member('case_trace/application_result.json'))
    if app.get('success') is not True or app.get('real_application') is not True or app.get('status') != 'REAL_SLICER_AUTOMASK_EXPLORATORY_TRACE_COMPLETE':
        raise ValueError('Actual automatic-mask Slicer application did not complete')
    manifest_relative = 'case_trace/trace/manifest.json'
    m = json.loads(read_member(manifest_relative))
    if m.get('status') != 'complete_exploratory_automask_trace_no_clinical_claim' or m.get('case_id') != '1BA001':
        raise ValueError('Observed A001 automatic-mask trace is not complete')
    if m.get('implementation') != 'upstream_slicer_automask_instrumented_exploratory' or m.get('input_mask_argument', 'MISSING') is not None:
        raise ValueError('Not the original inputMask=None branch')
    if m.get('model_sha256') != MODEL_SHA256 or m.get('slicer_version') != '5.10.0' or m.get('slicer_revision') != 'a2b6d08':
        raise ValueError('Checkpoint or actual Slicer identity differs')
    expected_source = json.loads((Path(__file__).resolve().parents[1] / 'vendor/upstream_manifest.json').read_text())['files_sha256']
    if m.get('upstream_files_sha256') != expected_source:
        raise ValueError('Reviewed original source hashes differ')
    for key, original in [('mr', 'mr'), ('ct', 'ct'), ('evaluation_mask', 'mask')]:
        if m['inputs'][key]['sha256'] != PINS[f'1BA001/{original}.nii.gz'][1]:
            raise ValueError('Different source input bytes: ' + key)
    for key in ['mri_trace_matches_original_compose_exactly', 'mask_trace_matches_original_compose_exactly',
                'captured_planes_reproduce_actual_upstream_median_exactly', 'upstream_show_all_files']:
        if m.get(key) is not True:
            raise ValueError('Missing exact instrumentation check: ' + key)
    calls = m.get('actual_cli_calls', [])
    if [c['module'] for c in calls] != ['BRAINSROIAuto', 'N4ITKBiasFieldCorrection'] or any(c['status'] != 'Completed' for c in calls):
        raise ValueError('Actual original CLI sequence did not complete')
    brain, n4 = calls[0]['parameters'], calls[1]['parameters']
    if brain.get('numberOfThreads') != 4 or brain.get('fillValue') != 0:
        raise ValueError('Original BRAINSROIAuto parameters differ')
    if not brain.get('inputVolume') or brain['inputVolume'] != n4.get('inputImageName'):
        raise ValueError('N4 did not use the same MRI node')
    if not brain.get('outputROIMaskVolume') or brain['outputROIMaskVolume'] != n4.get('maskImageName'):
        raise ValueError('N4 did not use the actual automatic-mask output node')
    for name in REQUIRED:
        desc = m['stages'][name]
        if Path(desc['path']).name != desc['path']:
            raise ValueError('Unsafe stage path')
        relative = 'case_trace/trace/' + desc['path']
        if checked.get(relative) != desc['sha256'] or desc['dtype'] != 'float32' or len(desc['shape']) != 3:
            raise ValueError('Required stage hash/descriptor mismatch: ' + name)
        h = header(open_member(relative))
        if h.get('descr') not in ('<f4', '=f4', 'f4') or list(h.get('shape', ())) != desc['shape']:
            raise ValueError('Required actual float32 NPY header mismatch: ' + name)
    native_shape = m['stages']['mri_native']['shape']
    if m['stages']['mask_generated_native']['shape'] != native_shape or m['actual_n4_native_geometry']['shape_zyx'] != native_shape:
        raise ValueError('Native mask/N4 shape mismatch')
    if not all(same_matrix(matrix, m['native_ijk_to_ras']) for matrix in [m['generated_mask_native_ijk_to_ras'], m['actual_n4_native_geometry']['ijk_to_ras']]):
        raise ValueError('Native mask/N4 geometry mismatch')
    return {'status': 'COMPLETE_REAL_AUTOMASK_A1_TRACE_VERIFIED_FOR_PRESPECIFIED_EXPANSION',
            'source_run_id': str(run_id), 'source_commit': commit,
            'manifest_sha256': member_sha(manifest_relative), 'internal_files_verified': len(checked),
            'required_stages_verified': len(REQUIRED), 'gate_uses_quality_outcomes': False,
            'clinical_accuracy_claim': False}


def verify(root, run_id, commit):
    if Path(root).is_file():
        with zipfile.ZipFile(root) as archive:
            return _verify(root, run_id, commit, archive)
    return _verify(root, run_id, commit)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--commit', required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error('Refusing to overwrite an existing receipt')
    result = verify(args.root, args.run_id, args.commit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(result['status'])


if __name__ == '__main__':
    main()
