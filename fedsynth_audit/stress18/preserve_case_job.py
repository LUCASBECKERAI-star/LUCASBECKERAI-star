#!/usr/bin/env python3
"""Preserve complete or failed case receipts and verify every retained large payload."""
import argparse
import json
import os
from pathlib import Path
import shutil

from cohort import CONDITIONS,get_case,sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'));ap.add_argument('--case-id',required=True)
    ap.add_argument('--result',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--originals',type=Path);ap.add_argument('--diagnostics',type=Path,required=True)
    ap.add_argument('--compute-outcome',required=True);a=ap.parse_args()
    case=get_case(a.repo/'fedsynth_audit/protocol/stress_18_frozen.csv',a.repo/'fedsynth_audit/protocol/primary_162_frozen.csv',a.case_id)
    summary=a.result/'summary';summary.mkdir(parents=True,exist_ok=True)
    receipt={**case,'job_status':'incomplete','compute_outcome':a.compute_outcome,'errors':[],
             'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),
             'large_payloads':[],'source_preservation_verifier_sha256':sha256(__file__)}
    status_path=summary/'case_status.json'
    if not status_path.exists():status_path.write_text(json.dumps({**case,'status':'incomplete','expected_conditions':list(CONDITIONS),'completed_conditions':[],
        'error':'Stress runner was not reached or did not produce its receipt'},indent=2)+'\n')
    if a.diagnostics.exists():shutil.copytree(a.diagnostics,summary/'diagnostics',dirs_exist_ok=True)
    if a.originals and a.originals.exists():
        target=summary/'original_acquisition';target.mkdir(exist_ok=True)
        for name in ('restoration_status.json','extraction_manifest.json','SHA256SUMS.txt'):
            if (a.originals/name).is_file():shutil.copy2(a.originals/name,target/name)
    try:
        meta=json.loads(status_path.read_text())
        if a.compute_outcome!='success' or meta.get('status')!='complete_fixed_ten_arms' or meta.get('completed_conditions')!=list(CONDITIONS):
            raise ValueError('Case did not complete all ten fixed arms')
        baseline=a.baseline/'case_modelspace.npz';base_manifest=a.baseline/'manifest.json'
        wanted=meta['baseline_identity']
        if sha256(baseline)!=wanted['sha256'] or sha256(base_manifest)!=wanted['inference_manifest_sha256']:
            raise ValueError('Preserved baseline bytes differ from analyzed baseline')
        receipt['baseline_npz_sha256']=sha256(baseline)
        for arm in meta['arm_records']:
            directory=a.result/'arms'/arm['condition'];payload=directory/'arrays.npz'
            if sha256(payload)!=arm['payload_sha256'] or payload.stat().st_size!=arm['payload_bytes'] or sha256(directory/'arm_manifest.json')!=arm['arm_manifest_sha256']:
                raise ValueError('Retained arm payload missing or changed: '+arm['condition'])
            receipt['large_payloads'].append({'condition':arm['condition'],'sha256':arm['payload_sha256'],'bytes':payload.stat().st_size})
        receipt['job_status']='complete_case_and_all_payloads_preserved'
    except Exception as error:receipt['errors'].append(f'{type(error).__name__}: {error}')
    (summary/'job_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    files=sorted(p for p in summary.rglob('*') if p.is_file() and p.name!='SUMMARY_SHA256SUMS.txt')
    (summary/'SUMMARY_SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(summary).as_posix()}\n' for p in files))
    print(json.dumps({'case_id':a.case_id,'status':receipt['job_status'],'errors':receipt['errors']}))
    return 0 if receipt['job_status']=='complete_case_and_all_payloads_preserved' else 2


if __name__=='__main__':raise SystemExit(main())
