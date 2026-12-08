#!/usr/bin/env python3
"""Gate expansion on a complete, hash-verified actual Slicer A1 trace.

No numerical or clinical acceptance threshold is applied here.
"""
import argparse
import json
from pathlib import Path
from verify_job_inputs import MODEL_SHA256, PINS, sha256

REQUIRED=['mri_native','mask_native','mri_n4','mri_crop','mri_resize','mri_pad',
          'mri_normalized','mask_crop','mask_resize','mask_pad','plane0','plane1',
          'plane2','median_fusion','crossplane_range']


def verify(root,run_id,commit):
    root=Path(root).resolve()
    job=json.loads((root/'job_provenance.json').read_text())
    if str(job.get('run_id'))!=str(run_id) or job.get('commit')!=commit:
        raise ValueError('Unexpected smoke job provenance')
    checked={}
    for line in (root/'SHA256SUMS.txt').read_text().splitlines():
        expected,relative=line.split('  ',1);p=(root/relative).resolve()
        if not p.is_relative_to(root):raise ValueError('Unsafe artifact path')
        actual=sha256(p)
        if actual!=expected:raise ValueError(f'Artifact internal hash mismatch: {relative}')
        checked[relative]=actual
    app=json.loads((root/'case_trace/application_result.json').read_text())
    if not app.get('success') or app.get('status')!='REAL_SLICER_TRACE_COMPLETE_NO_PARITY_ADJUDICATION':
        raise ValueError('Smoke application did not complete real inference')
    manifest_path=root/'case_trace/trace/manifest.json'
    m=json.loads(manifest_path.read_text())
    if m.get('status')!='complete_trace_no_parity_claim' or m.get('case_id')!='1BA001':
        raise ValueError('A1 smoke trace is incomplete')
    if m.get('implementation')!='upstream_slicer_instrumented' or m.get('model_sha256')!=MODEL_SHA256:
        raise ValueError('Wrong implementation or checkpoint')
    if m.get('slicer_version')!='5.10.0' or m.get('slicer_revision')!='a2b6d08':
        raise ValueError('Wrong real Slicer version')
    source=json.loads((Path(__file__).resolve().parents[1]/'vendor/upstream_manifest.json').read_text())
    if m.get('upstream_files_sha256')!=source['files_sha256']:
        raise ValueError('Smoke upstream source hashes differ')
    if m.get('upstream_show_all_files') is not True:raise ValueError('Wrong recorded original display option')
    for modality in ['mr','ct','mask']:
        if m['inputs'][modality]['sha256']!=PINS[f'1BA001/{modality}.nii.gz'][1]:
            raise ValueError('Smoke source bytes differ')
    for key in ['mri_trace_matches_original_compose_exactly','mask_trace_matches_original_compose_exactly',
                'captured_planes_reproduce_actual_upstream_median_exactly']:
        if m.get(key) is not True:raise ValueError(f'Smoke instrumentation check missing: {key}')
    for stage in REQUIRED:
        desc=m['stages'][stage];relative='case_trace/trace/'+desc['path']
        if checked.get(relative)!=desc['sha256'] or desc['dtype']!='float32' or len(desc['shape'])!=3:
            raise ValueError(f'Smoke stage is missing or inconsistent: {stage}')
    return {'status':'COMPLETE_REAL_SLICER_A1_TRACE_VERIFIED_FOR_TECHNICAL_EXPANSION',
            'source_run_id':str(run_id),'source_commit':commit,'manifest_sha256':sha256(manifest_path),
            'internal_files_verified':len(checked),'required_stages_verified':len(REQUIRED),
            'numerical_parity_adjudicated':False,'clinical_accuracy_claim':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--run-id',required=True)
    ap.add_argument('--commit',required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():ap.error('Refusing to overwrite an existing receipt')
    result=verify(args.root,args.run_id,args.commit)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['status'])


if __name__=='__main__':main()
