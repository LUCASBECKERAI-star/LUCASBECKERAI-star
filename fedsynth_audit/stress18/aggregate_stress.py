#!/usr/bin/env python3
"""Require the entire fixed 18-by-10 result, all 342 declared contrast rows and preserved identities."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys

from cohort import CONDITIONS,CONTRASTS,STRESS_SHA256,PRIMARY_SHA256,MODEL_SHA256,load_cohort,sha256
from verify_release import load_release
from identity import verify_primary_aggregate,AUDIT_ROOT
from binding import load_bound_release
sys.path.insert(0,str(AUDIT_ROOT/'parity_stress'))
from run_stress import paired_contrasts
from runtime_export import REGIONAL_FEATURES,VERSION as QA_VERSION


def verify_baseline_comparison(comparison,policy,voxel_count):
    if comparison.get('policy')!=policy or comparison.get('passed') is not True:
        raise ValueError('Baseline did not meet the declared reproduction policy')
    quantities=comparison.get('planes',{})
    if set(quantities)!=set(policy['quantities']):raise ValueError('Missing baseline comparison quantity')
    for row in quantities.values():
        values=row.get('fixed_nonzero_mask',{})
        mean=values.get('mean_abs_difference_hu');maximum=values.get('max_abs_difference_hu')
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0 for v in (mean,maximum)):
            raise ValueError('Invalid baseline comparison statistic')
        if values.get('n')!=voxel_count or values.get('within_declared_policy') is not True or row.get('output_background_exact_minus1024') is not True:
            raise ValueError('Baseline ROI or exact output background differs')
        if mean>policy['mean_abs_difference_hu'] or maximum>policy['max_abs_difference_hu'] or mean>maximum:
            raise ValueError('Reported baseline difference exceeds the fixed technical limit')


def verify_runtime_rows(stored,rows,case,arm_descriptions):
    if len(stored)!=10 or {r['condition'] for r in stored}!=set(CONDITIONS):
        raise ValueError('Expected exactly ten rows of the existing runtime QA features')
    by_condition={r['condition']:r for r in rows};output=[]
    fields=set(case)|{'condition','full_mae_hu','bone_mae_hu','full_n','bone_n'}|set(REGIONAL_FEATURES)
    for raw in stored:
        if set(raw)!=fields:raise ValueError('Runtime feature table schema changed')
        if any(raw[k]!=str(v) for k,v in case.items()):raise ValueError('Runtime feature case/role identity differs')
        value={**case,'condition':raw['condition']}
        for key in REGIONAL_FEATURES+['full_mae_hu','bone_mae_hu','full_n','bone_n']:
            text=raw[key]
            number=None if text=='' else float(text)
            if number is not None and not math.isfinite(number):raise ValueError('Nonfinite serialized runtime feature')
            if key.endswith('_missing') or key.endswith('_n'):
                if number is None or number!=int(number) or number<0:raise ValueError('Invalid runtime count/missing flag')
                number=int(number)
                if key.endswith('_missing') and number not in (0,1):raise ValueError('Missing flag must be binary')
            value[key]=number
        for key in ('mean_range_hu','p95_range_hu','mean_mad_hu','pred_bone_fraction'):
            if value[key] is None or value[key]<0:raise ValueError('Missing or negative global runtime feature')
        if not 0<=value['pred_bone_fraction']<=1:raise ValueError('Invalid predicted bone fraction')
        for key in REGIONAL_FEATURES:
            if value[key] is not None and value[key]<0:raise ValueError('Negative dispersion/fraction feature')
        for key in ('pred_bone_mean_range_hu','pred_bone_p95_range_hu','pred_bone_mean_mad_hu'):
            if (value[key] is None)!=(value['pred_bone_missing']==1):raise ValueError('Predicted bone missingness differs')
        if (value['pred_interface_mean_range_hu'] is None)!=(value['pred_interface_missing']==1):
            raise ValueError('Predicted interface missingness differs')
        target=by_condition[value['condition']]
        if value['full_mae_hu']!=target['full_mae_hu'] or value['bone_mae_hu']!=target['bone_ge200_mae_hu'] or value['full_n']!=target['full_n'] or value['bone_n']!=target['bone_ge200_n']:
            raise ValueError('QA targets or support differ from fixed-ROI stress outcomes')
        desc=arm_descriptions[value['condition']]
        if value!=desc.get('runtime_qa_features_and_targets') or desc.get('runtime_qa_extractor_version')!=QA_VERSION or desc.get('runtime_qa_extractor_sha256')!=sha256(AUDIT_ROOT/'regionalqa/regional_qa.py'):
            raise ValueError('Runtime QA table differs from original arm extractor receipt')
        output.append(value)
    return output


def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def write_rows(path,rows):
    if not rows:raise ValueError('Refusing to release an empty summary table')
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def verify_payloads(root):
    seen=set()
    for line in (root/'SUMMARY_SHA256SUMS.txt').read_text().splitlines():
        wanted,name=line.split('  ',1);p=(root/name).resolve()
        if root.resolve() not in p.parents or name in seen:raise ValueError('Invalid or duplicate summary member')
        if sha256(p)!=wanted:raise ValueError('Summary payload hash mismatch: '+name)
        seen.add(name)
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='SUMMARY_SHA256SUMS.txt'}
    if seen!=actual:raise ValueError('Unlisted or missing summary payloads')


def parse_case_rows(rows,case):
    if len(rows)!=10 or {r['condition'] for r in rows}!=set(CONDITIONS):raise ValueError('Expected exactly ten fixed arm rows')
    result=[]
    for raw in rows:
        if raw['case_id']!=case['case_id'] or raw['center']!=case['center'] or raw['cohort_role']!=case['cohort_role'] or raw['in_primary_162']!=str(case['in_primary_162']):
            raise ValueError('Arm table case/center/role mismatch')
        row={**case,'condition':raw['condition']}
        for key,value in raw.items():
            if key in row:continue
            if key.endswith('_n'):
                number=int(value)
                if number<0 or str(number)!=value:raise ValueError('Invalid region voxel count')
            else:
                number=None if value=='' else float(value)
                if number is not None and not math.isfinite(number):raise ValueError('Nonfinite endpoint in result table')
            row[key]=number
        if row['full_n']<=0:raise ValueError('Empty fixed evaluation support')
        if sum(row[k] for k in ('low_ct_lt_minus200_n','soft_minus200_to_lt200_n','bone_200_to_lt500_n','dense_ge500_n'))!=row['full_n']:
            raise ValueError('Disjoint intensity groups do not exhaust the fixed support')
        if row['bone_ge200_n']!=row['bone_200_to_lt500_n']+row['dense_ge500_n']:raise ValueError('Combined bone count differs')
        for prefix in ('full','low_ct_lt_minus200','soft_minus200_to_lt200','bone_200_to_lt500','dense_ge500','bone_ge200'):
            for suffix in ('mae_hu','bias_hu'):
                v=row[prefix+'_'+suffix]
                if (row[prefix+'_n']==0)!=(v is None):raise ValueError('Missing-value status differs from region support')
                if suffix=='mae_hu' and v is not None and v<0:raise ValueError('Negative absolute error')
        result.append(row)
    reference={k:v for k,v in result[0].items() if k.endswith('_n')}
    if any({k:v for k,v in r.items() if k.endswith('_n')}!=reference for r in result):raise ValueError('Evaluation mask changed across arms')
    return result


def verify_contrasts(stored,rows,case):
    recalculated=paired_contrasts(rows)
    if len(stored)!=len(CONTRASTS) or {r['contrast'] for r in stored}!=set(CONTRASTS) or len(recalculated)!=len(CONTRASTS):
        raise ValueError('Missing or changed declared contrast set')
    expected={r['contrast']:r for r in recalculated};result=[]
    for row in stored:
        if row['case_id']!=case['case_id'] or row['center']!=case['center'] or row['cohort_role']!=case['cohort_role'] or row['in_primary_162']!=str(case['in_primary_162']):
            raise ValueError('Contrast identity mismatch')
        want=expected[row['contrast']]
        for key,value in want.items():
            if key in ('case_id','center','contrast'):continue
            actual=None if row[key]=='' else float(row[key])
            if actual!=value:raise ValueError('Stored contrast differs from recomputation: '+key)
        result.append({**want,'in_primary_162':case['in_primary_162'],'cohort_role':case['cohort_role']})
    return result


def descriptive(rows,key,groups):
    output=[]
    values=CONDITIONS if key=='condition' else CONTRASTS
    endpoints=[k for k in rows[0] if k.endswith('_mae_hu') or k.endswith('_bias_hu') or k in ('p95_range_hu','mean_range_hu','delta_p95_range_hu','delta_mean_range_hu')]
    for label,ids in groups.items():
        for value in values:
            selected=[r for r in rows if r[key]==value and r['case_id'] in ids]
            for metric in endpoints:
                finite=[r[metric] for r in selected if r[metric] is not None]
                output.append({'analysis_group':label,key:value,'metric':metric,'n_cases_expected':len(ids),'n_cases_with_endpoint':len(finite),
                  'mean':math.fsum(finite)/len(finite) if finite else None,'median':statistics.median(finite) if finite else None,
                  'min':min(finite) if finite else None,'max':max(finite) if finite else None})
    return output


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'))
    ap.add_argument('--summaries',type=Path,required=True);ap.add_argument('--primary-aggregate',type=Path,required=True)
    ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--binding-sha256',required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args(argv);repo=a.repo.resolve()
    if a.out.exists() and any(a.out.iterdir()):ap.error('Output directory must be new or empty')
    a.out.mkdir(parents=True,exist_ok=True)
    report={'status':'incomplete','expected_cases':18,'expected_condition_rows':180,'expected_contrast_rows':18*len(CONTRASTS),
      'primary_overlap_n':12,'additional_sensitivity_n':6,'stress_manifest_sha256':STRESS_SHA256,'primary_manifest_sha256':PRIMARY_SHA256,
      'large_arrays_reloaded_by_aggregator':False,'integrity_basis':'case producer lossless readback and pre-upload payload hashes; complete immutable case artifacts retained separately',
      'scope':'Patient-level descriptive technical stress analysis; all18 is a sensitivity set, not an enlarged primary validation cohort'}
    try:
        gate,cases,gate_hash,primary_status,index=load_bound_release(repo,a.binding,a.binding_sha256,a.primary_aggregate)
        expected={r['case_id']:r for r in cases};paths=list(a.summaries.rglob('case_status.json'))
        if len(paths)!=18:raise ValueError(f'Expected exactly18 case summaries, found{len(paths)}')
        seen=set();baseline_hashes=set();source_mr=set();source_ct=set();run_ids=set();commits=set();snapshots=set()
        rows=[];contrasts=[];identities=[];array_index=[];qa_rows=[]
        for path in paths:
            root=path.parent;verify_payloads(root);m=json.loads(path.read_text());case_id=m['case_id']
            if case_id not in expected or case_id in seen:raise ValueError('Duplicate or unexpected stress case')
            case=expected[case_id];seen.add(case_id)
            if m.get('status')!='complete_fixed_ten_arms' or m.get('completed_conditions')!=list(CONDITIONS) or m.get('expected_conditions')!=list(CONDITIONS):
                raise ValueError('Incomplete fixed ten-arm case: '+case_id)
            if any(m.get(k)!=v for k,v in case.items()):raise ValueError('Case role mismatch')
            if m.get('gate_sha256')!=gate_hash or m.get('model_sha256')!=MODEL_SHA256 or m.get('primary_replay_run_id')!=gate['primary_replay_run_id']:
                raise ValueError('Case release/checkpoint identity differs')
            if m.get('stress_manifest_sha256')!=STRESS_SHA256 or m.get('primary_manifest_sha256')!=PRIMARY_SHA256 or m.get('source_snapshot_sha256')!=gate['reviewed_source_manifest_sha256']:
                raise ValueError('Case cohort or reviewed source snapshot differs')
            if m.get('upstream_binding_sha256')!=a.binding_sha256 or sha256(root/'upstream_binding.json')!=a.binding_sha256:
                raise ValueError('Case used a different upstream execution binding')
            if not m.get('baseline_reproduction',{}).get('passed') or m['baseline_reproduction']['policy']!=gate['baseline_reproduction_policy']:
                raise ValueError('Baseline did not meet the predeclared technical reproduction policy')
            job=json.loads((root/'job_receipt.json').read_text())
            if job.get('job_status')!='complete_case_and_all_payloads_preserved' or job.get('compute_outcome')!='success' or len(job.get('large_payloads',[]))!=10:
                raise ValueError('Large case payload preservation incomplete')
            if any(job.get(k)!=v for k,v in case.items()) or job.get('run_id')!=m.get('run_id') or job.get('commit')!=m.get('commit'):
                raise ValueError('Preservation receipt belongs to a different case or execution')
            identity=m['baseline_identity'];base=json.loads((root/'baseline_manifest.json').read_text())
            if sha256(root/'baseline_manifest.json')!=identity['inference_manifest_sha256'] or base['case_id']!=case_id or base['center']!=case['center'] or base['case_npz']['sha256']!=identity['sha256'] or base['model_sha256']!=MODEL_SHA256:
                raise ValueError('Baseline identity changed after analysis')
            if base.get('status')!='complete_trace_no_parity_claim' or base.get('worker_sha256')!=primary_status['worker_sha256'] or base.get('worker_sha256')!=sha256(AUDIT_ROOT/'full162/run_compact_case.py'):
                raise ValueError('Baseline producer status or accepted worker differs')
            if m.get('exact_slice_activation_counts')!=base.get('slice_activation_counts') or job.get('baseline_npz_sha256')!=identity['sha256']:
                raise ValueError('Preserved baseline or exact-one activation differs')
            if any(base['inputs'][kind]['sha256']!=identity['source_inputs_sha256'][kind] for kind in ('mr','ct','mask')):
                raise ValueError('Original source identities differ from baseline manifest')
            if identity['sha256'] in baseline_hashes:raise ValueError('Different patients reuse the same baseline NPZ')
            baseline_hashes.add(identity['sha256'])
            for kind,used in [('mr',source_mr),('ct',source_ct)]:
                digest=identity['source_inputs_sha256'][kind]
                if digest in used:raise ValueError('Different stress patients reuse identical original '+kind)
                used.add(digest)
            if case['in_primary_162']:
                p=index[case_id]
                if identity['sha256']!=p['npz_sha256'] or identity['inference_manifest_sha256']!=p['case_manifest_sha256']:
                    raise ValueError('Primary-overlap baseline differs from primary identity index')
            elif case_id in index:raise ValueError('Additional case inserted into primary index')
            records=m.get('arm_records',[])
            if [r['condition'] for r in records]!=list(CONDITIONS):raise ValueError('Incomplete preserved condition index')
            arm_descriptions={}
            for arm in records:
                desc_path=root/'arm_manifests'/(arm['condition']+'.json');desc=json.loads(desc_path.read_text())
                if sha256(desc_path)!=arm['arm_manifest_sha256'] or desc['case_id']!=case_id or desc['condition']!=arm['condition'] or desc['baseline_npz_sha256']!=identity['sha256']:
                    raise ValueError('Retained arm provenance mismatch')
                if desc['payload']['sha256']!=arm['payload_sha256'] or desc['payload']['bytes']!=arm['payload_bytes'] or not desc['payload']['lossless_readback_verified'] or not desc['inference_performed']:
                    raise ValueError('Retained float32 arm payload receipt incomplete')
                if any(desc.get(k)!=v for k,v in case.items()) or desc.get('model_sha256')!=MODEL_SHA256 or desc.get('status')!='complete_arm_no_clinical_claim' or desc.get('baseline_manifest_sha256')!=identity['inference_manifest_sha256']:
                    raise ValueError('Arm checkpoint/case/producer identity differs')
                if desc['payload'].get('dtype')!='float32' or desc['payload'].get('shape')!=[256,256,256] or set(desc['payload'].get('keys',[]))!={'mr','plane0','plane1','plane2','median_fusion','crossplane_range','crossplane_mad'}:
                    raise ValueError('Arm float32 payload schema changed')
                match=[p for p in job['large_payloads'] if p['condition']==arm['condition']]
                if len(match)!=1 or match[0]['sha256']!=arm['payload_sha256'] or match[0]['bytes']!=arm['payload_bytes']:
                    raise ValueError('Pre-upload arm hash differs from producer')
                array_index.append({**case,'condition':arm['condition'],'artifact_name':f'fedsynthstress18-arm-{case_id}-{arm["condition"]}',
                  'npz_sha256':arm['payload_sha256'],'npz_bytes':arm['payload_bytes'],'arm_manifest_sha256':arm['arm_manifest_sha256']})
                arm_descriptions[arm['condition']]=desc
            block=parse_case_rows(csv_rows(root/'stress_case_condition.csv'),case)
            verify_baseline_comparison(m['baseline_reproduction'],gate['baseline_reproduction_policy'],block[0]['full_n'])
            qa=m.get('runtime_qa_export',{})
            if qa.get('n_rows')!=10 or qa.get('features')!=REGIONAL_FEATURES or qa.get('extractor_version')!=QA_VERSION or qa.get('extractor_sha256')!=sha256(AUDIT_ROOT/'regionalqa/regional_qa.py') or qa.get('new_features_or_fits') is not False:
                raise ValueError('Runtime QA export receipt differs from the frozen extractor')
            qa_rows.extend(verify_runtime_rows(csv_rows(root/'runtime_features_targets.csv'),block,case,arm_descriptions))
            rows.extend(block);contrasts.extend(verify_contrasts(csv_rows(root/'paired_contrasts.csv'),block,case))
            run_ids.add(str(m.get('run_id')));commits.add(str(m.get('commit')));snapshots.add(m.get('source_snapshot_sha256'))
            identities.append({**case,'baseline_npz_sha256':identity['sha256'],'baseline_manifest_sha256':identity['inference_manifest_sha256'],
              'baseline_origin':identity['baseline_origin'],'mr_sha256':identity['source_inputs_sha256']['mr'],'ct_sha256':identity['source_inputs_sha256']['ct'],
              'mask_sha256':identity['source_inputs_sha256']['mask'],'summary_manifest_sha256':sha256(root/'SUMMARY_SHA256SUMS.txt')})
        if seen!=set(expected) or len(rows)!=180 or len(contrasts)!=18*len(CONTRASTS) or len(qa_rows)!=180:raise ValueError('Final set is not the fixed18-by10 experiment')
        if len(run_ids)!=1 or len(commits)!=1 or len(snapshots)!=1:raise ValueError('Mixed stress attempts or source snapshots')
        if os.environ.get('GITHUB_RUN_ID') and run_ids!={os.environ['GITHUB_RUN_ID']}:
            raise ValueError('Stress case receipts do not belong to this execution')
        rows.sort(key=lambda r:(r['case_id'],CONDITIONS.index(r['condition'])));contrasts.sort(key=lambda r:(r['case_id'],CONTRASTS.index(r['contrast'])))
        write_rows(a.out/'stress18_all_case_conditions.csv',rows);write_rows(a.out/'stress18_all_paired_contrasts.csv',contrasts)
        qa_rows.sort(key=lambda r:(r['case_id'],CONDITIONS.index(r['condition'])))
        write_rows(a.out/'runtime_features_targets.csv',qa_rows)
        for role in ('primary_overlap','additional_sensitivity'):
            write_rows(a.out/f'{role}_case_conditions.csv',[r for r in rows if r['cohort_role']==role])
            write_rows(a.out/f'{role}_paired_contrasts.csv',[r for r in contrasts if r['cohort_role']==role])
            write_rows(a.out/f'{role}_runtime_features_targets.csv',[r for r in qa_rows if r['cohort_role']==role])
        groups={'primary_overlap_12':{c['case_id'] for c in cases if c['in_primary_162']},
                'additional_sensitivity_6':{c['case_id'] for c in cases if not c['in_primary_162']},'all18_sensitivity':set(expected)}
        write_rows(a.out/'descriptive_condition_summary.csv',descriptive(rows,'condition',groups))
        write_rows(a.out/'descriptive_contrast_summary.csv',descriptive(contrasts,'contrast',groups))
        write_rows(a.out/'verified_case_identity.csv',sorted(identities,key=lambda r:r['case_id']))
        write_rows(a.out/'preserved_array_index.csv',sorted(array_index,key=lambda r:(r['case_id'],r['condition'])))
        report.update(status='complete_exact_stress18_ten_arms',n_cases=18,n_condition_rows=180,n_contrast_rows=18*len(CONTRASTS),
          run_id=next(iter(run_ids)),commit=next(iter(commits)),source_snapshot_sha256=next(iter(snapshots)),
          gate_sha256=gate_hash,primary_replay_run_id=gate['primary_replay_run_id'],no_cases_or_arms_silently_removed=True,
          n_runtime_feature_target_rows=180,runtime_features=REGIONAL_FEATURES,
          runtime_extractor_sha256=sha256(AUDIT_ROOT/'regionalqa/regional_qa.py'),
          new_arm_or_ROI_selection=False,new_model_training=False)
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}'
        (a.out/'aggregation_status.json').write_text(json.dumps(report,indent=2)+'\n');raise
    (a.out/'aggregation_status.json').write_text(json.dumps(report,indent=2)+'\n')
    files=sorted(p for p in a.out.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt')
    (a.out/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in files))
    print(json.dumps({k:report[k] for k in ('status','n_cases','n_condition_rows','n_contrast_rows')},indent=2))


if __name__=='__main__':main()
