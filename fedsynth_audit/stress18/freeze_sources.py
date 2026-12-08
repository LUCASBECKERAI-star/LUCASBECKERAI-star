#!/usr/bin/env python3
"""Freeze only Stress18 and its actual dependencies; never modify a release gate."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from cohort import sha256


def source_mapping(root,workspace_layout=False):
    root=Path(root).resolve()
    code=root/'code' if workspace_layout else root/'fedsynth_audit'
    stress=code/'stress18';result={}
    for path in sorted(stress.iterdir()):
        if path.is_file() and path.suffix in ('.py','.mjs','.txt','.md'):
            result['fedsynth_audit/stress18/'+path.name]=path
    dependencies=(
        'parity_stress/audit_common.py','parity_stress/stress_conditions.py','parity_stress/run_stress.py',
        'parity_stress/requirements-inference.txt','parity_stress/vendor/headless/pilot.py',
        'parity_stress/vendor/headless/pilot_area.py','parity_stress/vendor/headless/pilot_official.py',
        'full162/run_compact_case.py','full162/historical_metrics.py','full162/verify_restoration.py',
        'full162/requirements-full162.txt','regionalqa/regional_qa.py',
    )
    for name in dependencies:result['fedsynth_audit/'+name]=code/name
    result['fedsynth_audit/retry_fetch_wrapper.mjs']=root/'execution/retry_fetch_wrapper.mjs' if workspace_layout else code/'retry_fetch_wrapper.mjs'
    for name in ('primary_162_frozen.csv','stress_18_frozen.csv'):
        result['fedsynth_audit/protocol/'+name]=(root/'protocol' if workspace_layout else code/'protocol')/name
    result['.github/workflows/fedsynth-stress18-preserved.yml']=root/'execution/stress18_preserved_workflow.yml' if workspace_layout else root/'.github/workflows/fedsynth-stress18-preserved.yml'
    return result


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--workspace-layout',action='store_true',help='--repo is the local strengthening_20261208 directory')
    a=ap.parse_args(argv);mapping=source_mapping(a.repo,a.workspace_layout)
    record={name:sha256(path) for name,path in sorted(mapping.items())}
    target=(a.repo/'code' if a.workspace_layout else a.repo/'fedsynth_audit')/'stress18/source_code_sha256.json'
    target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'source_manifest_sha256':sha256(target),'files':len(record),'release_gate_changed':False,
      'full162_workflow_or_trainer_modified':False},indent=2))


if __name__=='__main__':main()
