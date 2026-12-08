#!/usr/bin/env python3
"""Replay exactly one frozen six-case chunk and retain all lossless case outputs."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from cohort import get_chunk,sha256,PRIMARY_SHA256

AUDIT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AUDIT_ROOT))
from regionalqa.regional_qa import verify_case_source


def table(path,rows,columns):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--cohort',type=Path,required=True)
    ap.add_argument('--batch',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--threads',type=int,default=2)
    args=ap.parse_args(argv);chunk=get_chunk(args.cohort,args.batch)
    if args.threads!=2: ap.error('Frozen replay requires exactly two N4/ORT intra-op threads')
    if args.out.exists() and any(args.out.iterdir()): ap.error('Output directory must be new or empty')
    args.out.mkdir(parents=True,exist_ok=True);summary=args.out/'summaries';summary.mkdir()
    (args.out/'cases').mkdir();(summary/'case_manifests').mkdir();(summary/'bone_dice').mkdir();(summary/'historical_metrics').mkdir()
    report={'batch':args.batch,'center':chunk['center'],'expected_case_ids':chunk['case_ids'],
      'primary_manifest_sha256':PRIMARY_SHA256,'status':'incomplete','completed_case_ids':[],
      'failures':[],'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),
      'worker_source_sha256':sha256(Path(__file__).with_name('run_compact_case.py'))}
    save(summary/'chunk_status.json',report)
    receipt=json.loads((args.data/'restoration_status.json').read_text())
    if receipt.get('restoration_status')!='complete' or receipt.get('expected_case_ids')!=chunk['case_ids'] or receipt.get('cohort_manifest_sha256')!=PRIMARY_SHA256:
        raise ValueError('Restored inputs are not exactly this frozen batch')
    for name in ('restoration_status.json','extraction_manifest.json','SHA256SUMS.txt'):
        shutil.copy2(args.data/name,summary/('original_'+name))
    rows=[];native_rows=[];seen_npz=set();seen_input_mr=set();seen_input_ct=set()
    for case_id in chunk['case_ids']:
        out=args.out/'cases'/case_id
        command=[sys.executable,str(Path(__file__).with_name('run_compact_case.py')),
          '--data',str(args.data),'--case-id',case_id,'--model',str(args.model),'--out',str(out),'--threads','2']
        with (summary/f'{case_id}_console.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        manifest=out/'manifest.json'
        if manifest.exists(): shutil.copy2(manifest,summary/'case_manifests'/f'{case_id}.json')
        if result.returncode:
            report['failures'].append({'case_id':case_id,'phase':'inference','returncode':result.returncode})
        else:
            try:
                npz=out/'case_modelspace.npz';source=verify_case_source(case_id,chunk['center'],npz,manifest)
                meta=json.loads(manifest.read_text())
                if source['sha256'] in seen_npz: raise ValueError('Two cases share identical NPZ bytes')
                if meta['inputs']['mr']['sha256'] in seen_input_mr or meta['inputs']['ct']['sha256'] in seen_input_ct:
                    raise ValueError('Two different cases reuse identical MRI or CT source bytes')
                seen_npz.add(source['sha256']);seen_input_mr.add(meta['inputs']['mr']['sha256']);seen_input_ct.add(meta['inputs']['ct']['sha256'])
                rows.append({'case_id':case_id,'center':chunk['center'],'npz_path':str(npz.resolve()),'manifest_path':str(manifest.resolve())})
                shutil.copy2(out/'bone_dice.json',summary/'bone_dice'/f'{case_id}.json')
                shutil.copy2(out/'historical_metrics.json',summary/'historical_metrics'/f'{case_id}.json')
                report['completed_case_ids'].append(case_id)
            except Exception as e: report['failures'].append({'case_id':case_id,'phase':'identity_gate','error':f'{type(e).__name__}: {e}'})
        native_rows.append({'case_id':case_id,'center':chunk['center'],
          **{f'{n}_path':str((args.data/case_id/f'{n}.nii.gz').resolve()) for n in ('mr','ct','mask')},
          'transform_json':str(manifest.resolve()) if manifest.exists() and json.loads(manifest.read_text()).get('array_transform') else ''})
        save(summary/'chunk_status.json',report)
    table(summary/'native_cases.csv',native_rows,['case_id','center','mr_path','ct_path','mask_path','transform_json'])
    native_command=[sys.executable,str(AUDIT_ROOT/'native_geometry_audit.py'),'--manifest',str(summary/'native_cases.csv'),'--out',str(summary/'native_geometry')]
    with (summary/'native_geometry_console.log').open('w') as log:
        native_result=subprocess.run(native_command,stdout=log,stderr=subprocess.STDOUT)
    if native_result.returncode: report['failures'].append({'phase':'native_geometry','returncode':native_result.returncode})
    # Do not publish QA/error rows from a silently reduced six-case batch.
    if [r['case_id'] for r in rows]==chunk['case_ids'] and not report['failures']:
        table(summary/'cases.csv',rows,['case_id','center','npz_path','manifest_path'])
        for phase,script in [('regionalqa',AUDIT_ROOT/'regionalqa/regional_qa.py'),('error_origin',AUDIT_ROOT/'inspect_error_origin.py')]:
            command=[sys.executable,str(script),'--manifest',str(summary/'cases.csv'),'--out',str(summary/phase)]
            with (summary/f'{phase}_console.log').open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode: report['failures'].append({'phase':phase,'returncode':result.returncode})
    report['status']='complete_all_six_preserved' if report['completed_case_ids']==chunk['case_ids'] and not report['failures'] else 'incomplete'
    save(summary/'chunk_status.json',report)
    # No self-reference: manifest hashes only the other summary payloads.
    files=sorted(p for p in summary.rglob('*') if p.is_file() and p.name!='SUMMARY_SHA256SUMS.txt')
    (summary/'SUMMARY_SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(summary).as_posix()}\n' for p in files))
    print(json.dumps(report,indent=2))
    return 0 if report['status']=='complete_all_six_preserved' else 2


if __name__=='__main__': raise SystemExit(main())
