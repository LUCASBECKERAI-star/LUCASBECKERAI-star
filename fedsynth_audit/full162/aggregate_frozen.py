#!/usr/bin/env python3
"""Merge only a complete verified replay of the exact 162 frozen primary cases.

Consumes small summary artifacts. Large original/NPZ artifacts remain separate;
the aggregator does not pretend to re-read those large files from summaries.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import re

from cohort import load_frozen,sha256,PRIMARY_SHA256

MODEL_SHA256='52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda'


def read_csv(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows: raise ValueError('Refusing to write an empty final table')
    columns=list(rows[0])
    if any(set(r)!=set(columns) for r in rows): raise ValueError('Mixed table schemas')
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def verify_summary_manifest(root):
    path=root/'SUMMARY_SHA256SUMS.txt';recorded={}
    for line in path.read_text().splitlines():
        wanted,name=line.split('  ',1);p=(root/name).resolve()
        if root.resolve() not in p.parents or name in recorded: raise ValueError('Invalid summary hash path')
        if sha256(p)!=wanted: raise ValueError('Summary hash mismatch: '+str(p))
        recorded[name]=wanted
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='SUMMARY_SHA256SUMS.txt'}
    if set(recorded)!=actual: raise ValueError('Summary manifest does not cover exactly its payloads')
    return sha256(path)


def require_cases(rows,ids,keys,per_case):
    got=[r['case_id'] for r in rows]
    if set(got)!=set(ids) or any(got.count(case)!=per_case for case in ids):
        raise ValueError('Table does not contain expected per-case rows')
    if len({tuple(row[k] for k in keys) for row in rows})!=len(rows): raise ValueError('Duplicate metric row keys')
    for row in rows:
        if row.get('center',row['case_id'][2])!=row['case_id'][2]: raise ValueError('Table center differs from case ID')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summaries',type=Path,required=True)
    ap.add_argument('--cohort',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(argv);frozen,lock=load_frozen(args.cohort);ids=[r['case_id'] for r in frozen]
    if args.out.exists() and any(args.out.iterdir()): ap.error('Output directory must be new or empty')
    args.out.mkdir(parents=True,exist_ok=True)
    status_paths=list(args.summaries.rglob('chunk_status.json'))
    report={'status':'incomplete','expected_n_cases':162,'expected_n_chunks':27,'primary_manifest_sha256':PRIMARY_SHA256,
      'scope':'Technical frozen cohort replay; no new model training, no Slicer parity or diagnostic equivalence claim',
      'large_originals_and_case_npz_read_again_by_aggregator':False,
      'large_file_integrity_basis':'producer lossless readback, original restoration receipts, per-case hashes and separately retained artifact bytes'}
    try:
        if len(status_paths)!=27: raise ValueError(f'Expected exactly 27 summary artifacts, found {len(status_paths)}')
        chunks={};producers={};raw_hashes={'mr':set(),'ct':set()};npz_hashes=set();rows_by_table={};dice_rows=[];historical_rows=[];historical_qa=[]
        identities=[];artifact_receipts=[];run_ids=set();commits=set();worker_hashes=set();source_sets=set()
        definitions={
          'regional_features_targets.csv':('regionalqa/regional_features_targets.csv',['case_id'],1),
          'regional_metrics.csv':('regionalqa/regional_metrics.csv',['case_id','region','prediction'],28),
          'error_origin_by_case.csv':('error_origin/error_origin_by_case.csv',['case_id','group'],6),
          'native_image_headers.csv':('native_geometry/native_image_headers.csv',['case_id','modality'],3),
          'native_grid_comparisons.csv':('native_geometry/native_grid_comparisons.csv',['case_id','pair'],3),
          'native_crop_mask_loss.csv':('native_geometry/native_crop_mask_loss.csv',['case_id'],1),
        }
        expected_chunks={c['batch']:c for c in lock['chunks']}
        for path in status_paths:
            root=path.parent;summary_hash=verify_summary_manifest(root);chunk=json.loads(path.read_text());batch=chunk['batch']
            if batch in chunks or batch not in expected_chunks: raise ValueError('Duplicate or unknown batch')
            expected=expected_chunks[batch]
            if chunk.get('status')!='complete_all_six_preserved' or chunk.get('expected_case_ids')!=expected['case_ids'] or chunk.get('completed_case_ids')!=expected['case_ids'] or chunk.get('failures'):
                raise ValueError('Incomplete or changed batch: '+batch)
            if chunk.get('primary_manifest_sha256')!=PRIMARY_SHA256 or chunk.get('center')!=expected['center']:
                raise ValueError('Batch cohort mismatch')
            run_ids.add(str(chunk.get('run_id')));commits.add(str(chunk.get('commit')));worker_hashes.add(chunk['worker_source_sha256'])
            acquisition=json.loads((root/'original_restoration_status.json').read_text())
            if acquisition.get('restoration_status')!='complete' or acquisition.get('expected_case_ids')!=expected['case_ids'] or acquisition.get('cohort_manifest_sha256')!=PRIMARY_SHA256:
                raise ValueError('Original acquisition differs from batch')
            originals={f['path']:f for f in acquisition['files']}
            for case in expected['case_ids']:
                manifest_path=root/'case_manifests'/f'{case}.json';meta=json.loads(manifest_path.read_text())
                if meta.get('case_id')!=case or meta.get('center')!=case[2] or meta.get('status')!='complete_trace_no_parity_claim' or meta.get('model_sha256')!=MODEL_SHA256:
                    raise ValueError('Case identity/provenance mismatch: '+case)
                if str(meta.get('run_id'))!=str(chunk.get('run_id')) or meta.get('source_commit')!=chunk.get('commit') or meta.get('worker_sha256')!=chunk.get('worker_source_sha256'):
                    raise ValueError('Producer run/commit/worker differs from chunk')
                payload=meta.get('case_npz',{});digest=payload.get('sha256','')
                if payload.get('path')!='case_modelspace.npz' or not re.fullmatch('[a-f0-9]{64}',digest) or payload.get('bytes',0)<=0 or not payload.get('lossless_array_readback_verified'):
                    raise ValueError('Incomplete preserved NPZ receipt: '+case)
                if digest in npz_hashes or case in producers: raise ValueError('Duplicate output bytes or case')
                npz_hashes.add(digest);producers[case]=meta
                source_sets.add(json.dumps(meta.get('source_files_sha256'),sort_keys=True))
                if meta['original_restoration_receipt']['sha256']!=sha256(root/'original_restoration_status.json'):
                    raise ValueError('Producer is not tied to original acquisition receipt')
                for kind in ('mr','ct','mask'):
                    item=originals.get(f'{case}/{kind}.nii.gz',{});source=meta['inputs'][kind]
                    if not item.get('valid') or item.get('sha256')!=source.get('sha256') or item.get('bytes')!=source.get('bytes') or item.get('archive_member')!=source.get('archive_member'):
                        raise ValueError('Source file identity mismatch: '+case+'/'+kind)
                    if kind in raw_hashes:
                        if source['sha256'] in raw_hashes[kind]: raise ValueError('Different cases reuse original '+kind+' bytes')
                        raw_hashes[kind].add(source['sha256'])
                dice_path=root/'bone_dice'/f'{case}.json'
                if sha256(dice_path)!=meta['bone_dice_sha256']: raise ValueError('Bone Dice metadata hash mismatch')
                dice=json.loads(dice_path.read_text())
                if dice['case_id']!=case or dice['center']!=case[2] or dice['npz_sha256']!=digest: raise ValueError('Bone Dice source mismatch')
                dice_rows.extend({'case_id':case,'center':case[2],**r} for r in dice['metrics'])
                historical_path=root/'historical_metrics'/f'{case}.json'
                if sha256(historical_path)!=meta['historical_metrics_sha256']: raise ValueError('Historical metric hash mismatch')
                historical=json.loads(historical_path.read_text())
                if historical['case_id']!=case or historical['npz_sha256']!=digest: raise ValueError('Historical metric source mismatch')
                historical_rows.extend(historical['metrics']);historical_qa.append(historical['qa'])
                identities.append({'case_id':case,'center':case[2],'batch':batch,'npz_sha256':digest,'npz_bytes':payload['bytes'],
                  'case_manifest_sha256':sha256(manifest_path),'mr_sha256':meta['inputs']['mr']['sha256'],
                  'ct_sha256':meta['inputs']['ct']['sha256'],'mask_sha256':meta['inputs']['mask']['sha256'],
                  'model_sha256':MODEL_SHA256,'modelspace_artifact_name':'fedsynth162-modelspace-'+case,
                  'originals_artifact_name':'fedsynth162-originals-'+case})
            for final,(relative,keys,count) in definitions.items():
                block=read_csv(root/relative);require_cases(block,expected['case_ids'],keys,count)
                rows_by_table.setdefault(final,[]).extend(block)
            for relative,status,nkey in [('regionalqa/provenance.json','EXPLORATORY_TECHNICAL_ANALYSIS','n_cases'),
                                         ('error_origin/provenance.json','COMPLETE_DESCRIPTIVE_POSTHOC','n_success'),
                                         ('native_geometry/provenance.json','COMPLETE_METADATA_AUDIT','n_audited')]:
                data=json.loads((root/relative).read_text())
                if data.get('status')!=status or data.get(nkey)!=6: raise ValueError('Incomplete analysis receipt: '+relative)
            chunks[batch]=chunk;artifact_receipts.append({'batch':batch,'summary_sha256_manifest':summary_hash})
        if set(producers)!=set(ids) or set(chunks)!=set(expected_chunks): raise ValueError('Final set is not exactly the frozen cohort')
        if len(run_ids)!=1 or len(commits)!=1 or len(worker_hashes)!=1 or len(source_sets)!=1:
            raise ValueError('Mixed runs, commits or inference implementations require explicit separate adjudication')
        require_cases(identities,ids,['case_id'],1);require_cases(dice_rows,ids,['case_id','prediction','threshold_hu'],8)
        require_cases(historical_rows,ids,['case_id','prediction'],4);require_cases(historical_qa,ids,['case_id'],1)
        for final,rows in rows_by_table.items():
            _,keys,count=definitions[final];require_cases(rows,ids,keys,count)
            rows.sort(key=lambda r:tuple(r[k] for k in keys));write_csv(args.out/final,rows)
        identities.sort(key=lambda r:ids.index(r['case_id']));write_csv(args.out/'verified_case_identity.csv',identities)
        dice_rows.sort(key=lambda r:(r['case_id'],r['prediction'],r['threshold_hu']));write_csv(args.out/'bone_dice_roi_and_historical.csv',dice_rows)
        historical_rows.sort(key=lambda r:(r['case_id'],r['prediction']));write_csv(args.out/'historical_reproduction_metrics.csv',historical_rows)
        historical_qa.sort(key=lambda r:r['case_id']);write_csv(args.out/'historical_reproduction_qa.csv',historical_qa)
        report.update(status='complete_exact_frozen_162',n_cases=162,n_chunks=27,centers={'A':54,'B':54,'C':54},
          run_id=next(iter(run_ids)),commit=next(iter(commits)),worker_sha256=next(iter(worker_hashes)),summary_receipts=artifact_receipts,
          no_new_cases_added=True,no_missing_cases_discarded=True,qa_model_training_performed=False)
    except Exception as e:
        report['error']=f'{type(e).__name__}: {e}'
        (args.out/'aggregation_status.json').write_text(json.dumps(report,indent=2)+'\n')
        raise
    (args.out/'aggregation_status.json').write_text(json.dumps(report,indent=2)+'\n')
    files=sorted(p for p in args.out.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt')
    (args.out/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in files))
    print(json.dumps({k:report[k] for k in ('status','n_cases','n_chunks','run_id','commit')},indent=2))


if __name__=='__main__': main()
