#!/usr/bin/env python3
"""One fixed real stress case, ten unchanged arms, strict provenance and retention."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from cohort import CONDITIONS,CONTRASTS,MODEL_SHA256,STRESS_SHA256,PRIMARY_SHA256,get_case,sha256
from identity import AUDIT_ROOT,verify_primary_aggregate,verify_baseline
from verify_release import load_release,validate_baseline_policy
from binding import load_bound_release

sys.path.insert(0,str(AUDIT_ROOT/'parity_stress'))
from audit_common import environment,require_model,require_model_arrays,write_json
from stress_conditions import condition_arrays,input_difference
from run_stress import metrics,paired_contrasts
from runtime_export import export_runtime_row,REGIONAL_FEATURES,VERSION as QA_VERSION


def compare_baseline(planes,fused,source,mask,policy):
    validate_baseline_policy(policy);rows={};passed=True
    with np.load(source,allow_pickle=False) as z:
        saved_planes={name:z[name] for name in ('plane0','plane1','plane2')}
        saved_median=np.median(np.stack(list(saved_planes.values())),axis=0).astype(np.float32)
        saved_median[mask==0]=-1024.
        for name,plane in [*planes.items(),('median_fusion',fused)]:
            saved=saved_median if name=='median_fusion' else saved_planes[name]
            if saved.dtype!=np.float32 or plane.dtype!=np.float32 or saved.shape!=plane.shape or not np.isfinite(saved).all():
                raise ValueError('Baseline plane is not finite matched float32')
            background_ok=bool(np.all(plane[mask==0]==-1024.) and np.all(saved[mask==0]==-1024.))
            values=np.abs(np.subtract(plane[mask!=0],saved[mask!=0],dtype=np.float64))
            if not values.size:raise ValueError('Empty baseline comparison support')
            mean=float(values.mean());maximum=float(values.max())
            ok=mean<=policy['mean_abs_difference_hu'] and maximum<=policy['max_abs_difference_hu'] and background_ok
            rows[name]={'fixed_nonzero_mask':{'n':int(values.size),'n_nonidentical':int(np.count_nonzero(values)),
              'mean_abs_difference_hu':mean,'max_abs_difference_hu':maximum,'within_declared_policy':bool(ok)},
              'output_background_exact_minus1024':background_ok}
            passed=passed and ok
    return {'passed':bool(passed),'policy':policy,'planes':rows,
            'interpretation':'Technical reproduction of accepted baseline outputs; not CT accuracy or clinical equivalence'}


def save_arm(path,arrays):
    shape=(256,256,256)
    if set(arrays)!={'mr','plane0','plane1','plane2','median_fusion','crossplane_range','crossplane_mad'}:
        raise ValueError('Changed arm payload schema')
    for name,value in arrays.items():
        if value.dtype!=np.float32 or value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid real arm array '+name)
    partial=path.with_suffix('.partial')
    with partial.open('wb') as f:np.savez_compressed(f,**arrays)
    partial.replace(path)
    with np.load(path,allow_pickle=False) as saved:
        for name,value in arrays.items():
            restored=saved[name]
            if restored.dtype!=np.float32 or not np.array_equal(restored,value):raise ValueError('Arm lossless readback failed')
    return {'path':path.name,'bytes':path.stat().st_size,'sha256':sha256(path),
            'keys':list(arrays),'shape':list(shape),'dtype':'float32','lossless_readback_verified':True}


def write_rows(path,rows):
    if not rows:return
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def seal_summary(root):
    files=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SUMMARY_SHA256SUMS.txt')
    (root/'SUMMARY_SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(root).as_posix()}\n' for p in files))


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'));ap.add_argument('--case-id',required=True)
    ap.add_argument('--primary-aggregate',type=Path,required=True);ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--binding',type=Path,required=True);ap.add_argument('--binding-sha256',required=True)
    ap.add_argument('--originals',type=Path);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--threads',type=int,default=2)
    a=ap.parse_args(argv);repo=a.repo.resolve()
    if a.threads!=2:ap.error('Exactly two threads required by the fixed stress plan')
    if a.out.exists() and any(a.out.iterdir()):ap.error('Refusing to overwrite previous stress outputs')
    a.out.mkdir(parents=True,exist_ok=True);summary=a.out/'summary';summary.mkdir();(a.out/'arms').mkdir()
    record={'status':'incomplete','case_id':a.case_id,'expected_conditions':list(CONDITIONS),'completed_conditions':[],
            'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),
            'stress_manifest_sha256':STRESS_SHA256,'primary_manifest_sha256':PRIMARY_SHA256,
            'model_sha256':MODEL_SHA256,'environment':environment(),'threads':2,
            'runner_sha256':sha256(__file__),'arm_records':[],
            'scope':'Technical perturbations of real MRI arrays; no extra patients and no diagnostic equivalence claim'}
    write_json(summary/'case_status.json',record)
    try:
        gate,_,gate_hash,primary_status,index=load_bound_release(repo,a.binding,a.binding_sha256,a.primary_aggregate)
        case=get_case(repo/'fedsynth_audit/protocol/stress_18_frozen.csv',repo/'fedsynth_audit/protocol/primary_162_frozen.csv',a.case_id)
        identity=verify_baseline(case,a.baseline,primary_status,index,a.originals)
        require_model(a.model)
        source=a.baseline/'case_modelspace.npz';manifest=a.baseline/'manifest.json'
        with np.load(source,allow_pickle=False) as z:
            base,ct,mask=[z[k] for k in ('mr','ct','mask')]
        if any(v.dtype!=np.float32 or v.shape!=(256,256,256) or not np.isfinite(v).all() for v in (base,ct,mask)):
            raise ValueError('Actual source case must contain matched finite float32 256-cube arrays')
        require_model_arrays(base,mask)
        meta=json.loads(manifest.read_text())
        activation=[int(sum(np.any(np.take(mask,i,axis=axis)==1) for i in range(mask.shape[axis]))) for axis in range(3)]
        if activation!=meta.get('slice_activation_counts'):raise ValueError('Exact-one slice activation differs from accepted baseline')
        for value in (base,ct,mask):value.setflags(write=False)
        record.update(case,gate_sha256=gate_hash,source_snapshot_sha256=sha256(repo/'fedsynth_audit/stress18/source_code_sha256.json'),
                      primary_replay_run_id=gate['primary_replay_run_id'],baseline_identity=identity,
                      upstream_binding_sha256=a.binding_sha256,exact_slice_activation_counts=activation,
                      evaluation_mask_policy='Same original mask!=0 in all ten arms; exact-one inference activation, exact-zero background',
                      ROI_policy='Existing disjoint CT intensity groups, unchanged; no anatomical air claim',
                      baseline_reproduction_policy=gate['baseline_reproduction_policy'])
        shutil.copy2(manifest,summary/'baseline_manifest.json')
        shutil.copy2(a.primary_aggregate/'aggregation_status.json',summary/'primary_aggregation_status.json')
        shutil.copy2(a.binding,summary/'upstream_binding.json')
        write_json(summary/'baseline_identity.json',identity);write_json(summary/'case_status.json',record)
        sys.path.insert(0,str(AUDIT_ROOT/'parity_stress/vendor/headless'))
        import pilot_official as po
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(a.model),sess_options=options,providers=['CPUExecutionProvider'])
        record['providers']=session.get_providers()
        rows=[];qa_rows=[];baseline_counts=None
        for position,(name,changed,specification) in enumerate(condition_arrays(base,mask,a.case_id)):
            if position>=len(CONDITIONS) or name!=CONDITIONS[position]:raise ValueError('Condition generator changed fixed arm order/set')
            started=time.perf_counter();input_change=input_difference(base,changed,mask)
            if name=='baseline' and not np.array_equal(changed,base):raise ValueError('Baseline input MRI differs from accepted input')
            planes,timing=po.infer_planes_official(session,changed,mask)
            for plane in planes.values():
                if plane.dtype!=np.float32 or plane.shape!=ct.shape or not np.isfinite(plane).all():raise ValueError('Invalid stress inference output')
                if not np.all(plane[mask==0]==-1024.):raise ValueError('Output background differs from exact -1024 rule')
            stack=np.stack([planes[f'plane{i}'] for i in range(3)])
            fused=np.median(stack,axis=0).astype(np.float32);spread=np.ptp(stack,axis=0).astype(np.float32)
            mad=np.median(np.abs(stack-fused),axis=0).astype(np.float32);del stack
            fused[mask==0]=-1024.;spread[mask==0]=0.;mad[mask==0]=0.
            comparison=compare_baseline(planes,fused,source,mask,gate['baseline_reproduction_policy']) if name=='baseline' else None
            directory=a.out/'arms'/name;directory.mkdir()
            payload=save_arm(directory/'arrays.npz',{'mr':changed,**planes,'median_fusion':fused,'crossplane_range':spread,'crossplane_mad':mad})
            values=metrics(ct,fused,spread,mask)
            counts={k:v for k,v in values.items() if k.endswith('_n')}
            if name=='baseline':baseline_counts=counts
            elif counts!=baseline_counts:raise ValueError('Evaluation ROI voxel counts changed between stress arms')
            row={**case,'condition':name,**values,'inference_seconds':sum(timing.values())};rows.append(row)
            qa_row=export_runtime_row(case,name,planes,mask,ct,fused,values);qa_rows.append(qa_row)
            arm={'case_id':a.case_id,'center':case['center'],'cohort_role':case['cohort_role'],'in_primary_162':case['in_primary_162'],
              'condition':name,'condition_specification':specification,'model_sha256':MODEL_SHA256,
              'baseline_npz_sha256':identity['sha256'],'baseline_manifest_sha256':identity['inference_manifest_sha256'],
              'input_difference':input_change,'payload':payload,'inference_by_plane_seconds':timing,
              'elapsed_seconds_including_lossless_export':time.perf_counter()-started,'evaluation_voxel_counts':counts,
              'runtime_qa_features_and_targets':qa_row,'runtime_qa_extractor_version':QA_VERSION,
              'runtime_qa_extractor_sha256':sha256(AUDIT_ROOT/'regionalqa/regional_qa.py'),
              'inference_performed':True,'status':'complete_arm_no_clinical_claim'}
            if comparison is not None:
                record['baseline_reproduction']=comparison;arm['baseline_reproduction']=comparison
                write_json(summary/'baseline_reproduction.json',comparison)
            write_json(directory/'arm_manifest.json',arm)
            (directory/'SHA256SUMS.txt').write_text(f"{sha256(directory/'arrays.npz')}  arrays.npz\n{sha256(directory/'arm_manifest.json')}  arm_manifest.json\n")
            record['arm_records'].append({'condition':name,'arm_manifest_sha256':sha256(directory/'arm_manifest.json'),
                'payload_sha256':payload['sha256'],'payload_bytes':payload['bytes'],'lossless_readback_verified':True})
            (summary/'arm_manifests').mkdir(exist_ok=True);shutil.copy2(directory/'arm_manifest.json',summary/'arm_manifests'/f'{name}.json')
            record['completed_conditions'].append(name);write_rows(summary/'stress_case_condition.csv',rows)
            write_rows(summary/'runtime_features_targets.csv',qa_rows)
            write_json(summary/'case_status.json',record)
            if comparison is not None and not comparison['passed']:
                raise ValueError('Baseline reproduction exceeds predeclared technical tolerance; later arms not executed')
            print(f'{a.case_id}: {name} complete; genuine source case, unchanged evaluation mask',flush=True)
            del planes,changed,fused,spread,mad
        if record['completed_conditions']!=list(CONDITIONS):raise ValueError('Not all ten fixed conditions completed')
        contrasts=paired_contrasts(rows)
        if len(contrasts)!=len(CONTRASTS) or {r['contrast'] for r in contrasts}!=set(CONTRASTS):raise ValueError('Missing or changed fixed contrasts')
        for row in contrasts:row.update(in_primary_162=case['in_primary_162'],cohort_role=case['cohort_role'])
        write_rows(summary/'paired_contrasts.csv',contrasts)
        record['runtime_qa_export']={'n_rows':len(qa_rows),'features':REGIONAL_FEATURES,'extractor_version':QA_VERSION,
            'extractor_sha256':sha256(AUDIT_ROOT/'regionalqa/regional_qa.py'),'new_features_or_fits':False,
            'mask_provenance_note':'CT-free features conditional on the supplied unchanged dataset mask; MRI-only mask provenance is not established.'}
        record['status']='complete_fixed_ten_arms';write_json(summary/'case_status.json',record);seal_summary(summary)
        return 0
    except Exception as error:
        record['status']='incomplete';record['error']=f'{type(error).__name__}: {error}'
        write_json(summary/'case_status.json',record);seal_summary(summary);raise


if __name__=='__main__':raise SystemExit(main())
