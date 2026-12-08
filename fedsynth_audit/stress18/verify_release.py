#!/usr/bin/env python3
"""Require concrete shared Slicer review plus a completed frozen 162-case replay."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import re

from cohort import load_cohort,sha256,STRESS_SHA256,PRIMARY_SHA256,MODEL_SHA256,CONDITIONS


def validate_baseline_policy(policy):
    if not isinstance(policy,dict) or not policy.get('declared_at') or not policy.get('rationale'):
        raise ValueError('A declared baseline reproduction policy is required before stress execution')
    if policy.get('scope')!=['fixed_nonzero_mask'] or policy.get('quantities')!=['plane0','plane1','plane2','median_fusion']:
        raise ValueError('Baseline policy must cover three planes and median inside the unchanged nonzero mask')
    for key in ('max_abs_difference_hu','mean_abs_difference_hu'):
        value=policy.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError('Invalid or missing declared baseline tolerance: '+key)
    if policy['max_abs_difference_hu']!=1.0 or policy['mean_abs_difference_hu']!=0.01:
        raise ValueError('The fixed prospective engineering thresholds are max 1.0 HU and mean 0.01 HU')
    if any(policy.get(k) is not True for k in ('input_hashes_exact','evaluation_roi_exact','exact_one_slice_activation_exact')) or policy.get('output_background_hu_exact')!=-1024.0:
        raise ValueError('Exact input, ROI, slice activation and background rules are required')
    return policy


def in_repo(repo,name):
    path=(repo/name).resolve()
    if repo not in path.parents:raise ValueError('Review/source path escapes repository')
    return path


def load_release(repo):
    repo=Path(repo).resolve();gate_path=repo/'fedsynth_audit/protocol/stress18_release_gate.json'
    gate=json.loads(gate_path.read_text())
    if gate.get('status')!='APPROVED_FOR_FROZEN_STRESS18':
        raise ValueError('Stress18 remains blocked; no fetch or model inference authorized by the technical gate')
    primary_gate=json.loads((repo/'fedsynth_audit/protocol/full162_release_gate.json').read_text())
    if primary_gate.get('status')!='APPROVED_FOR_FROZEN_TECHNICAL_REPLAY':raise ValueError('Primary technical release is not approved')
    if gate.get('stress_manifest_sha256')!=STRESS_SHA256 or gate.get('primary_manifest_sha256')!=PRIMARY_SHA256 or gate.get('model_sha256')!=MODEL_SHA256:
        raise ValueError('Stress gate cohort/checkpoint identity mismatch')
    decision=gate.get('parity_review_record')
    if not isinstance(decision,dict) or decision!=primary_gate.get('parity_review_record') or not decision.get('path') or not decision.get('sha256'):
        raise ValueError('Stress and primary replay must reference the identical concrete Slicer review')
    if sha256(in_repo(repo,decision['path']))!=decision['sha256']:raise ValueError('Slicer review record hash mismatch')
    mode=gate.get('primary_replay_binding_mode')
    if mode not in ('same_run_successful_aggregate','pinned_previous_run'):raise ValueError('Unknown primary replay binding mode')
    if mode=='pinned_previous_run':
        run=gate.get('primary_replay_run_id')
        if isinstance(run,bool) or not isinstance(run,int) or run<=0:raise ValueError('Pinned completed primary run ID required')
        for key in ('primary_aggregation_status_sha256','primary_case_identity_sha256'):
            if not re.fullmatch('[a-f0-9]{64}',str(gate.get(key,''))):raise ValueError('Pinned previous-run hash required: '+key)
    if gate.get('conditions')!=list(CONDITIONS) or gate.get('threads')!=2 or gate.get('max_parallel_cases')!=2:
        raise ValueError('Stress arm/thread plan differs from frozen specification')
    validate_baseline_policy(gate.get('baseline_reproduction_policy'))
    snapshot=repo/'fedsynth_audit/stress18/source_code_sha256.json'
    if sha256(snapshot)!=gate.get('reviewed_source_manifest_sha256'):raise ValueError('Reviewed stress source snapshot differs')
    for name,want in json.loads(snapshot.read_text()).items():
        if sha256(in_repo(repo,name))!=want:raise ValueError('Reviewed stress dependency changed: '+name)
    rows=load_cohort(repo/'fedsynth_audit/protocol/stress_18_frozen.csv',repo/'fedsynth_audit/protocol/primary_162_frozen.csv')
    return gate,rows,sha256(gate_path)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'));a=ap.parse_args()
    gate,rows,gate_hash=load_release(a.repo)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            f.write('primary_run_id='+str(gate.get('primary_replay_run_id') or '')+'\n')
            f.write('matrix='+json.dumps({'include':rows},separators=(',',':'))+'\n')
    print(json.dumps({'status':'technical_release_verified','gate_sha256':gate_hash,'n_stress':18,'primary_overlap':12,'additional_sensitivity':6,'primary_replay_binding_mode':gate['primary_replay_binding_mode']},indent=2))


if __name__=='__main__':main()
