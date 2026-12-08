#!/usr/bin/env python3
"""Bind actual upstream artifacts after completion, including reusable same-run calls."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re

from cohort import sha256,PRIMARY_SHA256
from verify_release import load_release
from identity import verify_primary_aggregate


def resolve_run(gate,provided):
    value=str(provided or gate.get('primary_replay_run_id') or '')
    if not re.fullmatch('[1-9][0-9]*',value):raise ValueError('A concrete completed baseline_run_id is required')
    if gate['primary_replay_binding_mode']=='same_run_successful_aggregate':
        if value!=os.environ.get('GITHUB_RUN_ID'):raise ValueError('Reusable same-run binding must reference the actual current GitHub run')
    elif value!=str(gate['primary_replay_run_id']):raise ValueError('Previous run differs from reviewed pin')
    return int(value)


def bind_upstream(repo,aggregate,gate,gate_hash,run_id):
    aggregate=Path(aggregate)
    observed={'primary_replay_run_id':run_id,
              'primary_aggregation_status_sha256':sha256(aggregate/'aggregation_status.json'),
              'primary_case_identity_sha256':sha256(aggregate/'verified_case_identity.csv')}
    if gate['primary_replay_binding_mode']=='pinned_previous_run':
        if any(gate[k]!=v for k,v in observed.items()):raise ValueError('Previous-run artifacts do not match reviewed pins')
    effective={**gate,**observed}
    status,index=verify_primary_aggregate(aggregate,effective,Path(repo)/'fedsynth_audit/protocol/primary_162_frozen.csv')
    if gate['primary_replay_binding_mode']=='same_run_successful_aggregate' and status.get('commit')!=os.environ.get('GITHUB_SHA'):
        raise ValueError('Same-run primary aggregation belongs to a different source commit')
    return {**observed,'static_gate_sha256':gate_hash,
      'source_snapshot_sha256':sha256(Path(repo)/'fedsynth_audit/stress18/source_code_sha256.json'),
      'primary_manifest_sha256':PRIMARY_SHA256,'primary_worker_sha256':status['worker_sha256'],
      'binding_mode':gate['primary_replay_binding_mode'],'authenticated_current_run_id':os.environ.get('GITHUB_RUN_ID'),
      'n_verified_primary_cases':len(index),'binding_created_after_successful_primary_aggregation':True,
      'explanation':'Observed execution-result hashes are recorded after the complete upstream artifact exists. No future hash is invented and no scientific arm/ROI choice is changed.'}


def load_bound_release(repo,binding_path,binding_sha256,primary_aggregate):
    repo=Path(repo).resolve();gate,rows,gate_hash=load_release(repo)
    if sha256(binding_path)!=binding_sha256:raise ValueError('Upstream execution binding differs from the plan-job output')
    binding=json.loads(Path(binding_path).read_text())
    if binding.get('static_gate_sha256')!=gate_hash or binding.get('source_snapshot_sha256')!=sha256(repo/'fedsynth_audit/stress18/source_code_sha256.json'):
        raise ValueError('Binding was produced under a different reviewed technical release')
    if binding.get('binding_mode')!=gate['primary_replay_binding_mode'] or binding.get('primary_manifest_sha256')!=PRIMARY_SHA256:
        raise ValueError('Binding mode or cohort differs')
    if binding.get('binding_created_after_successful_primary_aggregation') is not True:
        raise ValueError('Binding does not document completion before result hashing')
    run=resolve_run(gate,binding.get('primary_replay_run_id'))
    if binding['binding_mode']=='same_run_successful_aggregate' and str(binding.get('authenticated_current_run_id'))!=str(run):
        raise ValueError('Binding did not originate from the authenticated current run')
    keys=('primary_replay_run_id','primary_aggregation_status_sha256','primary_case_identity_sha256')
    if gate['primary_replay_binding_mode']=='pinned_previous_run' and any(binding[k]!=gate[k] for k in keys):
        raise ValueError('Binding differs from reviewed previous-run pins')
    effective={**gate,**{k:binding[k] for k in keys}}
    status,index=verify_primary_aggregate(primary_aggregate,effective,repo/'fedsynth_audit/protocol/primary_162_frozen.csv')
    if binding['binding_mode']=='same_run_successful_aggregate' and status.get('commit')!=os.environ.get('GITHUB_SHA'):
        raise ValueError('Same-run primary source commit differs from the caller')
    if binding.get('primary_worker_sha256')!=status['worker_sha256'] or binding.get('n_verified_primary_cases')!=162:
        raise ValueError('Binding worker or primary case count differs')
    return effective,rows,gate_hash,status,index


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--baseline-run-id',default='');ap.add_argument('--primary-aggregate',type=Path)
    ap.add_argument('--out',type=Path);ap.add_argument('--resolve-only',action='store_true')
    ap.add_argument('--verify-existing',type=Path);ap.add_argument('--expected-sha256');a=ap.parse_args()
    if a.verify_existing:
        if a.primary_aggregate is None or not a.expected_sha256:ap.error('Verification requires the aggregate and expected binding SHA256')
        gate,rows,gate_hash,status,index=load_bound_release(a.repo,a.verify_existing,a.expected_sha256,a.primary_aggregate)
        print(json.dumps({'status':'actual_upstream_binding_verified','n_primary_cases':len(index),'n_stress_cases':len(rows),'primary_run_id':gate['primary_replay_run_id']}))
        return
    gate,rows,gate_hash=load_release(a.repo);run=resolve_run(gate,a.baseline_run_id)
    outputs={'primary_run_id':str(run),'matrix':json.dumps({'include':rows},separators=(',',':'))}
    if not a.resolve_only:
        if a.primary_aggregate is None or a.out is None:ap.error('Binding requires actual aggregate artifact and output path')
        if a.out.exists():ap.error('Refusing to overwrite an upstream binding')
        binding=bind_upstream(a.repo,a.primary_aggregate,gate,gate_hash,run)
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(binding,indent=2)+'\n')
        outputs['binding_sha256']=sha256(a.out)
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:
            for key,value in outputs.items():f.write(key+'='+value+'\n')
    print(json.dumps({k:v for k,v in outputs.items() if k!='matrix'},indent=2))


if __name__=='__main__':main()
