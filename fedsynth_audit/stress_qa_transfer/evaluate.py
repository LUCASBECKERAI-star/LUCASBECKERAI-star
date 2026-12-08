#!/usr/bin/env python3
"""Apply every frozen center-held-out QA model to every fixed stress arm; no fit."""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np
from artifact_inputs import VerifiedArchive,bytes_sha,csv_data,json_data,select_inventory,sha256
from models import parameter_digest,predict_rows,replay_primary,verify_models

HERE=Path(__file__).resolve().parent
AUDIT_ROOT=HERE.parent
QUANTITIES=('observed_mae_hu','predicted_mae_hu','raw_predicted_mae_hu',
            'signed_prediction_error_hu','absolute_prediction_error_hu')


def require_fields(actual,expected,label):
    for key,value in expected.items():
        if actual.get(key)!=value:raise ValueError(label+' mismatch: '+key)


def validate_program():
    snapshot=json_data((HERE/'source_files_sha256.json').read_text())
    actual={p.name for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.json','.md','.txt') and p.name!='source_files_sha256.json'}
    if set(snapshot)!=actual:raise ValueError('Transfer source snapshot is incomplete or changed')
    for name,digest in snapshot.items():
        if Path(name).name!=name or sha256(HERE/name)!=digest:raise ValueError('Transfer source bytes changed after freeze')
    protocol=json_data((HERE/'protocol.json').read_text())
    sources={'trainer_sha256':AUDIT_ROOT/'regionalqa/train_regional_qa.py',
             'feature_extractor_sha256':AUDIT_ROOT/'regionalqa/regional_qa.py',
             'stress_contrast_source_sha256':AUDIT_ROOT/'parity_stress/run_stress.py',
             'stress_source_manifest_sha256':AUDIT_ROOT/'stress18/source_code_sha256.json'}
    for key,path in sources.items():
        if sha256(path)!=protocol[key]:raise ValueError('Bound released source changed: '+key)
    if np.__version__!=protocol['fit_versions']['numpy']:raise ValueError('Use the pinned NumPy runtime for preserved-parameter application')
    sys.path.insert(0,str(AUDIT_ROOT/'parity_stress'))
    from run_stress import paired_contrasts
    return protocol,paired_contrasts


def load_cohorts(primary_path,stress_path,protocol):
    if sha256(primary_path)!=protocol['primary_manifest_sha256'] or sha256(stress_path)!=protocol['stress_manifest_sha256']:
        raise ValueError('Original frozen cohort bytes differ')
    primary=csv_data(Path(primary_path).read_text());stress=csv_data(Path(stress_path).read_text())
    primary_map={r['case_id']:r['center'] for r in primary}
    if len(primary)!=162 or len(primary_map)!=162 or any(sum(c==center for c in primary_map.values())!=54 for center in 'ABC'):
        raise ValueError('Primary cohort is not exactly54 per center')
    if any(r.get('cohort_role')!='primary_162_frozen' for r in primary):raise ValueError('Primary cohort role differs')
    cases={}
    for row in stress:
        case=row['case_id'];center=row['center'];flag=row['in_primary_162']
        if case in cases or flag not in ('True','False') or (case in primary_map)!=(flag=='True') or center!=case[2]:
            raise ValueError('Stress cohort role or identity differs')
        cases[case]={'case_id':case,'center':center,'in_primary_162':flag=='True',
                     'cohort_role':'primary_overlap' if flag=='True' else 'additional_sensitivity'}
    if len(cases)!=18 or sum(c['in_primary_162'] for c in cases.values())!=12 or any(sum(c['center']==center for c in cases.values())!=6 for center in 'ABC'):
        raise ValueError('Stress cohort is not exact18 with12 primary-overlap')
    if {r['case_id'] for r in cases.values() if not r['in_primary_162']}!={'1BC001','1BC004','1BC006','1BC007','1BC008','1BC009'}:
        raise ValueError('Additional sensitivity identities changed')
    return primary_map,cases


def parse_features(raw,expected,protocol,stress=False):
    names=protocol['feature_groups']['regional12'];targets=protocol['target_order']
    columns={'case_id','center',*names,*targets}
    if stress:columns|={'condition','in_primary_162','cohort_role','full_n','bone_n'}
    rows=[];seen=set()
    for item in raw:
        if set(item)!=columns:raise ValueError('Fixed exported feature/target table schema differs')
        case=item['case_id']
        if case not in expected:raise ValueError('Unexpected feature-table case')
        row={'case_id':case,'center':item['center']}
        if stress:
            if any(item[k]!=str(v) for k,v in expected[case].items()):raise ValueError('Stress feature identity/role differs')
            if item['condition'] not in protocol['conditions']:raise ValueError('Unknown stress condition')
            row.update(expected[case],condition=item['condition']);identity=(case,item['condition'])
            for name in ('full_n','bone_n'):
                value=int(item[name])
                if str(value)!=item[name] or value<0:raise ValueError('Invalid original target-support count')
                row[name]=value
            if not 0<=row['bone_n']<=row['full_n']<=256**3 or row['full_n']==0:raise ValueError('Invalid fixed evaluation support')
        else:
            if item['center']!=expected[case]:raise ValueError('Primary feature-table center differs')
            identity=case
        if identity in seen:raise ValueError('Duplicate case/condition feature row')
        seen.add(identity)
        for name in names+targets:
            value=None if item[name]=='' else float(item[name])
            nullable=name in protocol['structural_nan_features'] or (stress and name=='bone_mae_hu' and row['bone_n']==0)
            if value is None and not nullable:raise ValueError('Missing required feature or target: '+name)
            if value is not None and (not math.isfinite(value) or value<0):raise ValueError('Nonfinite or negative feature/target')
            row[name]=value
        if not 0<=row['pred_bone_fraction']<=1:raise ValueError('Invalid predicted bone fraction')
        for name in ('pred_bone_missing','pred_interface_missing'):
            if row[name] not in (0.,1.):raise ValueError('Invalid fixed missingness indicator')
        missing=row['pred_bone_missing']==1
        if missing!=(row['pred_bone_fraction']==0):raise ValueError('Bone missingness and fraction differ')
        for name in ('pred_bone_mean_range_hu','pred_bone_p95_range_hu','pred_bone_mean_mad_hu'):
            if (row[name] is None)!=missing:raise ValueError('Bone feature structural missingness differs')
        if (row['pred_interface_mean_range_hu'] is None)!=(row['pred_interface_missing']==1) or row['pred_bone_missing']>row['pred_interface_missing']:
            raise ValueError('Interface feature structural missingness differs')
        if stress and (row['bone_mae_hu'] is None)!=(row['bone_n']==0):raise ValueError('Target missingness differs from unchanged bone support')
        rows.append(row)
    wanted={(case,condition) for case in expected for condition in protocol['conditions']} if stress else set(expected)
    if seen!=wanted:raise ValueError('Incomplete frozen feature table; no selective case/arm omission allowed')
    return rows


def verify_primary_and_qa(primary,qa,primary_map,protocol):
    expected={'status':'complete_exact_frozen_162','n_cases':162,'n_chunks':27,'centers':{'A':54,'B':54,'C':54},
      'primary_manifest_sha256':protocol['primary_manifest_sha256'],'run_id':str(protocol['run_id']),'commit':protocol['source_commit']}
    status=primary.json('aggregation_status.json');require_fields(status,expected,'Primary aggregate')
    identity=primary.csv('verified_case_identity.csv');index={r['case_id']:r for r in identity}
    if len(identity)!=162 or {case:r['center'] for case,r in index.items()}!=primary_map:raise ValueError('Primary source identity set differs')
    for row in identity:
        if row.get('model_sha256')!=protocol['synthesis_model_sha256']:raise ValueError('Primary synthesis checkpoint differs')
    for key in ('npz_sha256','mr_sha256','ct_sha256'):
        if len({r[key] for r in identity})!=162 or any(not re.fullmatch('[a-f0-9]{64}',r[key]) for r in identity):
            raise ValueError('Primary source image identity is duplicate or invalid')
    fit_inputs=qa.json('qa_diagnostics/verified_fit_inputs.json')
    require_fields(fit_inputs,{**expected,'verification_status':'VERIFIED_COMPLETE_PRIMARY_AGGREGATE_FOR_FIXED_QA_FIT',
      'aggregate_manifest_sha256':primary.member_sha('SHA256SUMS.txt'),
      'feature_table_sha256':primary.member_sha('regional_features_targets.csv'),
      'case_identity_table_sha256':primary.member_sha('verified_case_identity.csv')},'Original QA input binding')
    provenance=qa.json('qa_results/provenance.json')
    require_fields(provenance,{'status':'COMPLETE_EXPLORATORY_POSTHOC','software_test_only':False,'n_cases':162,'n_centers':3,
      'center_counts':{'A':54,'B':54,'C':54},'n_expected_folds':24,'n_failed_folds':0,
      'script_sha256':protocol['trainer_sha256'],'feature_extractor_sha256':protocol['feature_extractor_sha256'],
      'features_sha256':primary.member_sha('regional_features_targets.csv'),'cases_sha256':primary.member_sha('verified_case_identity.csv'),
      'feature_groups':protocol['feature_groups'],'target_order':protocol['target_order'],
      'no_hyperparameter_search':True,**protocol['fit_versions']},'Original QA model provenance')
    require_fields(provenance.get('frozen_primary_verification',{}),{'primary_manifest_sha256':protocol['primary_manifest_sha256'],
      'n_cases':162,'center_counts':{'A':54,'B':54,'C':54}},'QA frozen-primary receipt')
    if not provenance.get('python','').startswith('3.12.'):raise ValueError('Original QA fitting Python differs from the declared major/minor')
    features=parse_features(primary.csv('regional_features_targets.csv'),primary_map,protocol)
    models=verify_models(qa.json('qa_results/fold_models.json'),primary_map,protocol)
    folds=qa.csv('qa_results/fold_status.csv');seen=set()
    for fold in folds:
        key=(fold['target'],fold['model'],fold['heldout_center'])
        if key not in models or key in seen or fold['status']!='ok' or fold['failure']!='':raise ValueError('Missing/failed/duplicate original fold')
        if int(fold['n_train'])!=108 or int(fold['n_test'])!=54:raise ValueError('Wrong original fold size')
        seen.add(key)
    if seen!=set(models):raise ValueError('Fold status does not cover every exported model')
    replay=replay_primary(models,features,qa.csv('qa_results/loco_predictions.csv'),protocol)
    if len(replay)!=1296:raise ValueError('Parameter replay did not cover all1296 original LOCO predictions')
    return models,index,replay,provenance


def contrast_specification(paired_contrasts,protocol):
    conditions=protocol['conditions'];weights={};order=None
    # Algebraic unit-basis probes recover the EXISTING contrast definitions.
    # They are software metadata and never medical images or new case outcomes.
    for active in conditions:
        rows=[{'case_id':'SOFTWARE_CONTRAST_BASIS','center':'SOFTWARE','condition':c,'quantity_mae_hu':float(c==active)} for c in conditions]
        calculated=paired_contrasts(rows);names=[r['contrast'] for r in calculated]
        if len(names)!=protocol['n_contrasts'] or len(set(names))!=len(names):raise ValueError('Existing contrast function no longer has the frozen19 definitions')
        if order is None:order=names
        elif names!=order:raise ValueError('Contrast definitions depend on input values')
        for row in calculated:weights.setdefault(row['contrast'],{})[active]=row['delta_quantity_mae_hu']
    if any(sum(w.values())!=0 or any(v!=int(v) for v in w.values()) for w in weights.values()):raise ValueError('Expected existing integer paired contrasts')
    return order,weights


def verify_stress(stress,primary_index,cases,protocol,paired_contrasts,contrast_names):
    status=stress.json('aggregation_status.json')
    require_fields(status,{'status':'complete_exact_stress18_ten_arms','n_cases':18,'n_condition_rows':180,'n_contrast_rows':342,
      'n_runtime_feature_target_rows':180,'primary_overlap_n':12,'additional_sensitivity_n':6,
      'stress_manifest_sha256':protocol['stress_manifest_sha256'],'primary_manifest_sha256':protocol['primary_manifest_sha256'],
      'run_id':str(protocol['run_id']),'commit':protocol['source_commit'],'primary_replay_run_id':protocol['run_id'],
      'source_snapshot_sha256':protocol['stress_source_manifest_sha256'],'gate_sha256':protocol['stress_release_gate_sha256'],
      'runtime_features':protocol['feature_groups']['regional12'],'runtime_extractor_sha256':protocol['feature_extractor_sha256'],
      'no_cases_or_arms_silently_removed':True,'new_arm_or_ROI_selection':False,'new_model_training':False},'Complete stress aggregate')
    identities=stress.csv('verified_case_identity.csv');seen=set();npz=set();raw_mr=set();raw_ct=set()
    primary_hashes={kind:{r[kind+'_sha256'] for r in primary_index.values()} for kind in ('mr','ct')}
    for row in identities:
        case=row['case_id']
        if case not in cases or case in seen or any(row[k]!=str(v) for k,v in cases[case].items()):raise ValueError('Stress identity/role set differs')
        seen.add(case)
        for key,used in [('baseline_npz_sha256',npz),('mr_sha256',raw_mr),('ct_sha256',raw_ct)]:
            digest=row[key]
            if not re.fullmatch('[a-f0-9]{64}',digest) or digest in used:raise ValueError('Different stress cases reuse or lack image identities')
            used.add(digest)
        if cases[case]['in_primary_162']:
            p=primary_index[case]
            if row['baseline_origin']!='unchanged_completed_primary_replay_artifact' or row['baseline_npz_sha256']!=p['npz_sha256'] or row['baseline_manifest_sha256']!=p['case_manifest_sha256']:
                raise ValueError('Overlapping baseline does not belong to the completed primary replay')
            if any(row[k+'_sha256']!=p[k+'_sha256'] for k in ('mr','ct','mask')):raise ValueError('Overlapping original input identity differs')
        else:
            if case in primary_index or row['baseline_origin']!='new_additional_sensitivity_baseline_same_reviewed_path':raise ValueError('Additional sensitivity origin differs')
            if any(row[k+'_sha256'] in primary_hashes[k] for k in ('mr','ct')):raise ValueError('Additional sensitivity case reuses primary source image')
    if seen!=set(cases):raise ValueError('Not all eighteen source identities preserved')
    features=parse_features(stress.csv('runtime_features_targets.csv'),cases,protocol,stress=True)
    by_key={(r['case_id'],r['condition']):r for r in features}
    endpoints=stress.csv('stress18_all_case_conditions.csv');seen=set();reduced=[]
    for row in endpoints:
        key=(row['case_id'],row['condition'])
        if key not in by_key or key in seen:raise ValueError('Stress endpoint case/arm identity differs')
        seen.add(key);source=by_key[key]
        if any(row[k]!=str(v) for k,v in cases[row['case_id']].items()):raise ValueError('Endpoint study role differs')
        for target,metric,count in [('full_mae_hu','full_mae_hu','full_n'),('bone_mae_hu','bone_ge200_mae_hu','bone_ge200_n')]:
            actual=None if row[metric]=='' else float(row[metric]);n=int(row[count]);expected_n=source['full_n' if target=='full_mae_hu' else 'bone_n']
            if actual!=source[target] or n!=expected_n:raise ValueError('CT evaluation target or ROI differs from exported features')
        reduced.append({'case_id':row['case_id'],'center':row['center'],'condition':row['condition'],
          'full_mae_hu':source['full_mae_hu'],'bone_ge200_mae_hu':source['bone_mae_hu']})
    if seen!=set(by_key):raise ValueError('Incomplete180 endpoints')
    for case in cases:
        if len({(r['full_n'],r['bone_n']) for r in features if r['case_id']==case})!=1:raise ValueError('Original CT/evaluation support changed across arms')
    preserved=stress.csv('preserved_array_index.csv');seen=set()
    for row in preserved:
        key=(row['case_id'],row['condition'])
        if key not in by_key or key in seen or any(row[k]!=str(v) for k,v in cases[row['case_id']].items()):raise ValueError('Preserved arm index differs')
        if row['artifact_name']!=f'fedsynthstress18-arm-{key[0]}-{key[1]}' or int(row['npz_bytes'])<=0 or any(not re.fullmatch('[a-f0-9]{64}',row[k]) for k in ('npz_sha256','arm_manifest_sha256')):
            raise ValueError('Missing retained true-array artifact identity')
        seen.add(key)
    if seen!=set(by_key):raise ValueError('Not all180 true arm payloads were retained')
    expected={(r['case_id'],r['contrast']):r for r in paired_contrasts(reduced)};seen=set()
    for row in stress.csv('stress18_all_paired_contrasts.csv'):
        key=(row['case_id'],row['contrast'])
        if key not in expected or key in seen or row['contrast'] not in contrast_names:raise ValueError('Missing/duplicate original contrast')
        seen.add(key)
        if any(row[k]!=str(v) for k,v in cases[row['case_id']].items()):raise ValueError('Contrast case role differs')
        for name in ('delta_full_mae_hu','delta_bone_ge200_mae_hu'):
            actual=None if row[name]=='' else float(row[name])
            if actual!=expected[key][name]:raise ValueError('Retained CT-target contrast differs from existing function')
    if seen!=set(expected) or len(seen)!=342:raise ValueError('Not all342 original contrasts present')
    return features,identities,status


def make_predictions(features,models,protocol):
    rows=[]
    for (target,model,center),record in models.items():
        selected=sorted((r for r in features if r['center']==center),key=lambda r:(r['case_id'],protocol['conditions'].index(r['condition'])))
        pred,raw=predict_rows(record,selected)
        for item,value,unclipped in zip(selected,pred,raw):
            actual=item[target];signed=float(value)-actual if actual is not None else None
            rows.append({**{k:item[k] for k in ('case_id','center','in_primary_162','cohort_role','condition')},
              'target':target,'model':model,'heldout_center':center,'n_train':record['n_train'],
              'model_parameter_record_sha256':parameter_digest(record),'observed_mae_hu':actual,
              'predicted_mae_hu':float(value),'raw_predicted_mae_hu':float(unclipped),
              'signed_prediction_error_hu':signed,'absolute_prediction_error_hu':abs(signed) if signed is not None else None,
              'target_defined':actual is not None,'prediction_clipped':bool(unclipped<0)})
    baseline={(r['case_id'],r['target'],r['model']):r for r in rows if r['condition']=='baseline'}
    if len(rows)!=1440 or len(baseline)!=144:raise ValueError('Incomplete case/arm/target/model predictions')
    for row in rows:
        original=baseline[(row['case_id'],row['target'],row['model'])]
        for quantity in QUANTITIES:
            row['delta_from_own_baseline_'+quantity]=row[quantity]-original[quantity] if row[quantity] is not None and original[quantity] is not None else None
    return rows


def make_prediction_contrasts(predictions,paired_contrasts,protocol,names):
    grouped={};output=[]
    # Internal names only adapt to the existing function's *_mae_hu key filter.
    mapping={quantity:f'quantity_{i}_mae_hu' for i,quantity in enumerate(QUANTITIES)}
    for row in predictions:grouped.setdefault((row['case_id'],row['target'],row['model']),[]).append(row)
    for (_,target,model),block in grouped.items():
        block.sort(key=lambda r:protocol['conditions'].index(r['condition']))
        adapted=[{'case_id':r['case_id'],'center':r['center'],'condition':r['condition'],**{label:r[quantity] for quantity,label in mapping.items()}} for r in block]
        contrasts=paired_contrasts(adapted)
        if [r['contrast'] for r in contrasts]!=names:raise ValueError('Changed19-contrast set during model transfer')
        original=block[0]
        for row in contrasts:
            output.append({**{k:original[k] for k in ('case_id','center','in_primary_162','cohort_role','heldout_center','model_parameter_record_sha256')},
              'target':target,'model':model,'contrast':row['contrast'],
              **{'delta_'+quantity:row['delta_'+label] for quantity,label in mapping.items()}})
    if len(output)!=2736:raise ValueError('Not all18x19x2x4 prediction contrasts present')
    return output


def summarize_rows(rows,cases,protocol,key):
    groups={'primary_overlap_12':{c for c,r in cases.items() if r['in_primary_162']},
            'additional_sensitivity_6':{c for c,r in cases.items() if not r['in_primary_162']},'all18_sensitivity':set(cases)}
    levels=protocol['conditions'] if key=='condition' else list(dict.fromkeys(r['contrast'] for r in rows))
    quantities=list(QUANTITIES)+['delta_from_own_baseline_'+q for q in QUANTITIES] if key=='condition' else ['delta_'+q for q in QUANTITIES]
    summary=[]
    for group,ids in groups.items():
        for level in levels:
            for target in protocol['target_order']:
                for model in protocol['feature_groups']:
                    selected=[r for r in rows if r['case_id'] in ids and r[key]==level and r['target']==target and r['model']==model]
                    if len(selected)!=len(ids):raise ValueError('Incomplete descriptive group; no case omission allowed')
                    row={'analysis_group':group,key:level,'target':target,'model':model,'n_expected_cases':len(ids)}
                    for quantity in quantities:
                        values=[r[quantity] for r in selected if r[quantity] is not None]
                        row['n_defined_'+quantity]=len(values)
                        row['mean_'+quantity]=math.fsum(values)/len(values) if values else None
                        row['median_'+quantity]=statistics.median(values) if values else None
                    if key=='condition':
                        error=[r['signed_prediction_error_hu'] for r in selected if r['signed_prediction_error_hu'] is not None]
                        row['prediction_rmse_hu']=math.sqrt(math.fsum(e*e for e in error)/len(error)) if error else None
                    summary.append(row)
    return summary


def write_rows(path,rows):
    if not rows:raise ValueError('Refusing to export an empty complete table')
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inventory',type=Path,required=True,help='Authentic GitHub artifacts metadata JSON, artifacts list for the three exact result ZIPs')
    ap.add_argument('--primary-zip',type=Path,required=True);ap.add_argument('--qa-zip',type=Path,required=True);ap.add_argument('--stress-zip',type=Path,required=True)
    ap.add_argument('--primary-manifest',type=Path,required=True);ap.add_argument('--stress-manifest',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);a=ap.parse_args(argv)
    if a.out.exists():ap.error('Output directory must be new; no previous result is overwritten')
    a.out.mkdir(parents=True)
    report={'status':'INCOMPLETE_NO_TRANSFER_RELEASE','new_model_fitting':False,'new_feature_or_arm_selection':False,
      'bootstrap_or_significance_tests':False,'CT_used_as_predictor':False,
      'scope':'Descriptive frozen-model QA transfer on fixed stress18;12 primary overlap and6 additional sensitivity, no independent or clinical validation claim'}
    try:
        protocol,paired_contrasts=validate_program()
        primary_map,cases=load_cohorts(a.primary_manifest,a.stress_manifest,protocol)
        inventory=select_inventory(a.inventory,protocol)
        with ExitStack() as stack:
            archives={}
            for role,path,manifest in [('primary',a.primary_zip,'SHA256SUMS.txt'),('qa',a.qa_zip,'qa_diagnostics/SHA256SUMS.txt'),('stress',a.stress_zip,'SHA256SUMS.txt')]:
                archive=VerifiedArchive(path,inventory[role],manifest);stack.callback(archive.close);archives[role]=archive
            models,index,replay,model_provenance=verify_primary_and_qa(archives['primary'],archives['qa'],primary_map,protocol)
            names,weights=contrast_specification(paired_contrasts,protocol)
            features,identities,stress_status=verify_stress(archives['stress'],index,cases,protocol,paired_contrasts,names)
            predictions=make_predictions(features,models,protocol)
            contrasts=make_prediction_contrasts(predictions,paired_contrasts,protocol,names)
            feature_bytes=archives['stress'].read('runtime_features_targets.csv')
            report.update(input_artifacts={role:archive.receipt() for role,archive in archives.items()})
        predictions.sort(key=lambda r:(r['case_id'],protocol['conditions'].index(r['condition']),protocol['target_order'].index(r['target']),list(protocol['feature_groups']).index(r['model'])))
        contrasts.sort(key=lambda r:(r['case_id'],names.index(r['contrast']),protocol['target_order'].index(r['target']),list(protocol['feature_groups']).index(r['model'])))
        write_rows(a.out/'all18_stress_QA_predictions.csv',predictions)
        write_rows(a.out/'all18_stress_QA_contrasts.csv',contrasts)
        for role in ('primary_overlap','additional_sensitivity'):
            write_rows(a.out/(role+'_QA_predictions.csv'),[r for r in predictions if r['cohort_role']==role])
            write_rows(a.out/(role+'_QA_contrasts.csv'),[r for r in contrasts if r['cohort_role']==role])
        write_rows(a.out/'descriptive_condition_summary.csv',summarize_rows(predictions,cases,protocol,'condition'))
        write_rows(a.out/'descriptive_contrast_summary.csv',summarize_rows(contrasts,cases,protocol,'contrast'))
        write_rows(a.out/'original_primary_parameter_replay.csv',replay)
        write_rows(a.out/'verified_stress_case_identity.csv',identities)
        (a.out/'applied_fold_models.json').write_text(json.dumps(list(models.values()),indent=2,allow_nan=False)+'\n')
        (a.out/'applied_stress_features_targets.csv').write_bytes(feature_bytes)
        (a.out/'original_QA_training_provenance.json').write_text(json.dumps(model_provenance,indent=2,allow_nan=False)+'\n')
        (a.out/'provider_artifact_inventory.json').write_text(json.dumps({'artifacts':list(inventory.values())},indent=2,allow_nan=False)+'\n')
        (a.out/'existing_contrast_weights.json').write_text(json.dumps(weights,indent=2)+'\n')
        (a.out/'protocol.json').write_bytes((HERE/'protocol.json').read_bytes())
        report.update(status='COMPLETE_DESCRIPTIVE_FROZEN_QA_TRANSFER',n_cases=18,n_primary_overlap=12,n_additional_sensitivity=6,
          n_exported_models=24,n_parameter_replay_predictions=1296,n_stress_feature_rows=180,n_predictions=1440,n_contrast_rows=2736,
          source_run_id=protocol['run_id'],source_commit=protocol['source_commit'],inventory_sha256=sha256(a.inventory),
          source_manifest_sha256=sha256(HERE/'source_files_sha256.json'),protocol_sha256=sha256(HERE/'protocol.json'),
          python=sys.version,numpy=np.__version__,known_data_at_specification=protocol['status_at_specification'],
          numerical_parameter_replay_policy=protocol['parameter_replay_numerical_check'],
          maximum_primary_raw_prediction_difference_hu=max(abs(r['raw_prediction_difference_hu']) for r in replay),
          no_cases_or_arms_silently_removed=True,
          model_choice='Each case always uses the fold excluding its entire center; parameters are unchanged')
    except Exception as error:
        report['error']=f'{type(error).__name__}: {error}'
        (a.out/'provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        raise
    (a.out/'provenance.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    files=sorted(p for p in a.out.iterdir() if p.is_file())
    (a.out/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.name}\n' for p in files))
    print(json.dumps({k:report[k] for k in ('status','n_exported_models','n_predictions','n_contrast_rows')},indent=2))


if __name__=='__main__':main()
