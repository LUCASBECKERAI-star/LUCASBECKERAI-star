"""Bind stress data to the completed primary replay or exact additional originals."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import re
import sys

from cohort import sha256,PRIMARY_SHA256,MODEL_SHA256

AUDIT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AUDIT_ROOT))


def verify_primary_aggregate(root,gate,primary_manifest):
    root=Path(root);status_path=root/'aggregation_status.json';index_path=root/'verified_case_identity.csv'
    if sha256(primary_manifest)!=PRIMARY_SHA256:raise ValueError('Primary manifest changed')
    if sha256(status_path)!=gate['primary_aggregation_status_sha256'] or sha256(index_path)!=gate['primary_case_identity_sha256']:
        raise ValueError('Completed primary receipt or identity index hash mismatch')
    status=json.loads(status_path.read_text())
    if status.get('status')!='complete_exact_frozen_162' or status.get('n_cases')!=162 or status.get('n_chunks')!=27 or status.get('primary_manifest_sha256')!=PRIMARY_SHA256:
        raise ValueError('The primary replay is not complete for the frozen 162')
    if str(status.get('run_id'))!=str(gate['primary_replay_run_id']):raise ValueError('Wrong primary replay run')
    if status.get('worker_sha256')!=sha256(AUDIT_ROOT/'full162/run_compact_case.py'):
        raise ValueError('Completed primary worker differs from the currently reviewed baseline implementation')
    with Path(primary_manifest).open(newline='') as f:expected={r['case_id']:r['center'] for r in csv.DictReader(f)}
    with index_path.open(newline='') as f:rows=list(csv.DictReader(f))
    if len(rows)!=162 or len({r['case_id'] for r in rows})!=162 or {r['case_id']:r['center'] for r in rows}!=expected:
        raise ValueError('Primary identity index differs from frozen case/center set')
    for key in ('npz_sha256','mr_sha256','ct_sha256'):
        values=[r[key] for r in rows]
        if len(set(values))!=162 or any(not re.fullmatch('[a-f0-9]{64}',v) for v in values):
            raise ValueError('Duplicate or malformed primary '+key)
    if any(r['model_sha256']!=MODEL_SHA256 for r in rows):raise ValueError('Primary checkpoint identity differs')
    return status,{r['case_id']:r for r in rows}


def verify_baseline(case,baseline_dir,primary_status,primary_index,originals=None):
    from regionalqa.regional_qa import verify_case_source
    root=Path(baseline_dir).resolve();manifest=root/'manifest.json';npz=root/'case_modelspace.npz'
    result=verify_case_source(case['case_id'],case['center'],npz,manifest)
    meta=json.loads(manifest.read_text())
    if meta.get('implementation')!='archived_headless_functions_compact_instrumentation':
        raise ValueError('Baseline is not the accepted compact headless path')
    if meta.get('worker_sha256')!=primary_status.get('worker_sha256'):
        raise ValueError('Additional and primary baselines use different worker implementations')
    current=sha256(AUDIT_ROOT/'full162/run_compact_case.py')
    if meta.get('worker_sha256')!=current:raise ValueError('Baseline worker does not match reviewed source')
    for name in ('pilot.py','pilot_area.py','pilot_official.py'):
        if meta.get('source_files_sha256',{}).get(name)!=sha256(AUDIT_ROOT/'parity_stress/vendor/headless'/name):
            raise ValueError('Baseline inference dependency differs: '+name)
    if (meta.get('n4_threads'),meta.get('ort_intra_op_threads'),meta.get('ort_inter_op_threads'))!=(2,2,1):
        raise ValueError('Baseline thread settings differ from fixed plan')
    python=meta.get('environment',{}).get('python','')
    if not python.startswith('3.11.'):raise ValueError('Baseline Python major/minor differs from accepted 3.11 replay')
    if case['in_primary_162']:
        expected=primary_index.get(case['case_id'])
        if not expected or expected['case_manifest_sha256']!=sha256(manifest) or expected['npz_sha256']!=result['sha256'] or int(expected['npz_bytes'])!=npz.stat().st_size:
            raise ValueError('Reused primary baseline differs from its original identity index')
        for kind in ('mr','ct','mask'):
            if expected[f'{kind}_sha256']!=meta['inputs'][kind]['sha256']:raise ValueError('Reused primary source identity differs')
        origin='unchanged_completed_primary_replay_artifact'
    else:
        if case['case_id'] in primary_index:raise ValueError('Additional case was silently inserted into primary cohort')
        if originals is None:raise ValueError('Additional case requires its genuine original acquisition receipt')
        sys.path.insert(0,str(AUDIT_ROOT/'full162'))
        from run_compact_case import bound_inputs
        inputs,receipt=bound_inputs(Path(originals),case['case_id'])
        if inputs!=meta['inputs'] or receipt['sha256']!=meta['original_restoration_receipt']['sha256']:
            raise ValueError('Additional baseline differs from actual acquired originals')
        acquired=json.loads((Path(originals)/'restoration_status.json').read_text())
        if acquired.get('study_role')!=case:raise ValueError('Additional acquisition has wrong study role')
        for kind in ('mr','ct'):
            if inputs[kind]['sha256'] in {r[f'{kind}_sha256'] for r in primary_index.values()}:
                raise ValueError('Additional sensitivity case reuses a primary '+kind+' image')
        origin='new_additional_sensitivity_baseline_same_reviewed_path'
    result.update(cohort_role=case['cohort_role'],in_primary_162=case['in_primary_162'],baseline_origin=origin,
      source_inputs_sha256={k:meta['inputs'][k]['sha256'] for k in ('mr','ct','mask')},
      baseline_worker_sha256=meta['worker_sha256'],baseline_environment=meta['environment'])
    return result


def main():
    import argparse
    from binding import load_bound_release
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--primary-aggregate',type=Path,required=True)
    ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--binding-sha256',required=True);a=ap.parse_args()
    gate,_,_,status,index=load_bound_release(a.repo,a.binding,a.binding_sha256,a.primary_aggregate)
    print(json.dumps({'status':'complete_primary_identity_verified','n_cases':len(index),'run_id':status['run_id']}))


if __name__=='__main__':main()
