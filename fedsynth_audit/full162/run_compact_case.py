#!/usr/bin/env python3
"""One genuine case, archived inference functions, compact lossless retention.

This is a newly instrumented replay, not an unchanged historical worker or a
Slicer parity claim. The former full_worker.py deleted its volume outputs.
This worker preserves native files upstream and every model-space input/plane.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

AUDIT_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AUDIT_ROOT/'parity_stress'))
from audit_common import (environment,geometry_itk,require_binary_mask,require_model,
                          require_model_arrays,save_case_npz,sha256,write_json)
from historical_metrics import evaluate_historical

VERSION='frozen162-compact-archived-headless-replay-20261208-v1'


def bound_inputs(data,case_id):
    receipt=data/'restoration_status.json'
    record=json.loads(receipt.read_text())
    if record.get('restoration_status')!='complete':
        raise ValueError('Original restoration is not complete')
    entries={f['path']:f for f in record['files']}
    if len(entries)!=len(record['files']): raise ValueError('Duplicate source receipt entries')
    selected={}
    for kind in ('mr','ct','mask'):
        name=f'{case_id}/{kind}.nii.gz'; p=data/name; source=entries.get(name,{})
        if source.get('valid') is not True: raise ValueError('Original input not verified: '+name)
        if source.get('sha256')!=sha256(p) or source.get('bytes')!=p.stat().st_size:
            raise ValueError('Original bytes differ from acquisition receipt: '+name)
        member=source.get('archive_member','')
        if not (member==f'Task1/brain/{name}' or member.endswith(f'/Task1/brain/{name}')):
            raise ValueError('Original archive member does not bind to case ID: '+name)
        selected[kind]={'basename':p.name,'relative_path':name,'sha256':source['sha256'],
                        'bytes':source['bytes'],'archive_member':member}
    return selected,{'path':str(receipt.resolve()),'sha256':sha256(receipt),
                     'acquisition_run_id':record.get('run_id'),'acquisition_commit':record.get('commit'),
                     'cohort_manifest_sha256':record.get('cohort_manifest_sha256')}


def compact_model_arrays(base,mr_n4,ct_native,mask_native,transform):
    """Use exactly archived transformations, including float area mask semantics."""
    mr_native=np.asarray(mr_n4,dtype=np.float32)
    ct_native=np.asarray(ct_native,dtype=np.float32)
    mask_native=np.asarray(mask_native,dtype=np.float32)
    if not all(np.isfinite(a).all() for a in (mr_native,ct_native,mask_native)):
        raise ValueError('Nonfinite input before model-space transformation; no silent normalization repair')
    mr=base.normalize_mri(base.to_cube(mr_native,transform,1,0.0))
    ct=base.to_cube(ct_native,transform,1,-1024.0).astype(np.float32)
    mask=base.to_cube(mask_native,transform,0,0.0).astype(np.float32)
    require_model_arrays(mr,mask)
    if not np.isfinite(ct).all(): raise ValueError('Nonfinite model-space CT')
    return mr,ct,mask


def dice_in_roi(reference,prediction,roi,threshold):
    a=(reference>=threshold)&roi; b=(prediction>=threshold)&roi
    denominator=int(a.sum())+int(b.sum())
    return float(2*np.count_nonzero(a&b)/denominator) if denominator else None


def paired_bone_dice(ct,mask,planes):
    """Keep the old cube Dice distinct from equal-ROI Dice; no altered mask."""
    support=mask!=0; whole=np.ones(mask.shape,dtype=bool)
    fused=np.median(np.stack([planes[f'plane{i}'] for i in range(3)]),axis=0).astype(np.float32)
    fused[mask==0]=-1024.0
    rows=[]
    for name,pred in [*planes.items(),('median_fusion',fused)]:
        for threshold in (200,500):
            rows.append({'prediction':name,'threshold_hu':threshold,
              'historical_whole_cube_dice':dice_in_roi(ct,pred,whole,threshold),
              'equal_original_nonzero_mask_roi_dice':dice_in_roi(ct,pred,support,threshold),
              'roi_voxels':int(support.sum()),'reference_positive_in_roi':int(np.count_nonzero(support&(ct>=threshold))),
              'prediction_positive_in_roi':int(np.count_nonzero(support&(pred>=threshold)))})
    return rows


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--case-id',required=True)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True,help='New per-case directory')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--source-dir',type=Path,default=AUDIT_ROOT/'parity_stress/vendor/headless')
    args=ap.parse_args(argv)
    if not re.fullmatch(r'1B[ABC]\d{3}',args.case_id) or args.threads<1: ap.error('Invalid case ID or threads')
    if args.out.exists() and any(args.out.iterdir()): ap.error('Refusing to overwrite previous case output')
    model_hash=require_model(args.model)
    inputs,receipt=bound_inputs(args.data,args.case_id)
    args.out.mkdir(parents=True,exist_ok=True)
    meta={'analysis_version':VERSION,'status':'incomplete','case_id':args.case_id,'center':args.case_id[2],
      'implementation':'archived_headless_functions_compact_instrumentation','environment':environment(),
      'model_sha256':model_hash,'inputs':inputs,'original_restoration_receipt':receipt,
      'source_commit':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),
      'worker_sha256':sha256(__file__),'audit_common_sha256':sha256(AUDIT_ROOT/'parity_stress/audit_common.py'),
      'source_files_sha256':{n:sha256(args.source_dir/n) for n in ('pilot.py','pilot_area.py','pilot_official.py')},
      'n4_threads':args.threads,'ort_intra_op_threads':args.threads,'ort_inter_op_threads':1,
      'model_space_geometry':'array-only model grid; no native patient affine assigned',
      'claim_scope':'technical_replay_no_Slicer_parity_no_diagnostic_equivalence_no_external_validation',
      'mask_semantics':'original float area-resized mask; exact-one slice activation; exact-zero output background',
      'retention':'all six model-space arrays float32 in lossless NPZ; original native NIfTI bytes retained separately; no complete stage trace'}
    write_json(args.out/'manifest.json',meta)
    started=time.perf_counter()
    try:
        sys.path.insert(0,str(args.source_dir.resolve()))
        import SimpleITK as sitk
        import onnx
        import onnxruntime as ort
        import pilot_official as po
        base=po.pa._pilot
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
        onnx.checker.check_model(str(args.model))
        options=ort.SessionOptions();options.intra_op_num_threads=args.threads;options.inter_op_num_threads=1
        session=ort.InferenceSession(str(args.model),sess_options=options,providers=['CPUExecutionProvider'])
        meta['providers']=session.get_providers()
        images={n:sitk.ReadImage(str(args.data/args.case_id/f'{n}.nii.gz')) for n in ('mr','ct','mask')}
        meta['native_geometry']={n:geometry_itk(im) for n,im in images.items()}
        mr,ct,mask=images['mr'],images['ct'],images['mask']
        if not base.same_geometry(mask,mr):
            raise ValueError('Mask and MRI grids differ: compact parity path refuses unplanned mask registration')
        require_binary_mask(sitk.GetArrayFromImage(mask))
        if not np.isfinite(sitk.GetArrayViewFromImage(mr)).all() or not np.isfinite(sitk.GetArrayViewFromImage(ct)).all():
            raise ValueError('Nonfinite native MRI or CT; no silent repair')
        meta['ct_resampled_to_mri']=not base.same_geometry(ct,mr)
        if meta['ct_resampled_to_mri']: ct=base.resample_to_reference(ct,mr,False,-1024.0)
        t0=time.perf_counter();corrected=base.n4_correct(mr,mask);meta['n4_seconds']=time.perf_counter()-t0
        mr_native=sitk.GetArrayFromImage(corrected).astype(np.float32)
        transform=base.make_transform(tuple(mr_native.shape));meta['array_transform']=asdict(transform)
        mr_cube,ct_cube,mask_cube=compact_model_arrays(base,mr_native,sitk.GetArrayFromImage(ct),sitk.GetArrayFromImage(mask),transform)
        del mr_native,corrected,images,mr,ct,mask
        meta['mask_fractional_voxels']=int(np.count_nonzero((mask_cube>0)&(mask_cube<1)))
        meta['mask_nonzero_voxels']=int(np.count_nonzero(mask_cube))
        meta['slice_activation_counts']=[int(sum(np.any(np.take(mask_cube,i,axis=a)==1) for i in range(mask_cube.shape[a]))) for a in range(3)]
        write_json(args.out/'manifest.json',meta)
        planes,timing=po.infer_planes_official(session,mr_cube,mask_cube)
        meta['inference_seconds_by_plane']=timing
        npz=args.out/'case_modelspace.npz';temporary=args.out/'case_modelspace.npz.partial'
        save_case_npz(temporary,ct_cube,mr_cube,mask_cube,planes);temporary.replace(npz)
        meta['case_npz']={'path':npz.name,'sha256':sha256(npz),'bytes':npz.stat().st_size,
                           'keys':['ct','mr','mask','plane0','plane1','plane2'],'dtype':'float32','shape':list(mr_cube.shape),
                           'compression':'lossless ZIP deflate; no quantization'}
        # Verify saved content one array at a time; no second full stack in memory.
        arrays={'ct':ct_cube,'mr':mr_cube,'mask':mask_cube,**planes}
        with np.load(npz,allow_pickle=False) as saved:
            if set(saved.files)!=set(arrays): raise ValueError('Saved NPZ key mismatch')
            for name,array in arrays.items():
                check=saved[name]
                if check.dtype!=np.float32 or not np.array_equal(check,array): raise ValueError('Lossless read-back failed: '+name)
        meta['case_npz']['lossless_array_readback_verified']=True
        dice=paired_bone_dice(ct_cube,mask_cube,planes)
        write_json(args.out/'bone_dice.json',{'case_id':args.case_id,'center':args.case_id[2],
          'npz_sha256':meta['case_npz']['sha256'],'metrics':dice,
          'roi_policy':'same original mask!=0 applied to reference and prediction; whole cube kept separately as historical metric'})
        meta['bone_dice_sha256']=sha256(args.out/'bone_dice.json')
        historical_rows,historical_qa=evaluate_historical(base,args.case_id,ct_cube,mask_cube,planes)
        write_json(args.out/'historical_metrics.json',{'case_id':args.case_id,'center':args.case_id[2],
          'npz_sha256':meta['case_npz']['sha256'],'metrics':historical_rows,'qa':historical_qa,
          'low_ct_policy':'CT<-200 remains in full_valid and is reported as a neutral intensity stratum in the separate disjoint analysis; no anatomical air label',
          'historical_column_note':'bone_air_boundary is the old two-model-voxel morphology around CT>=200, not validated bone-air anatomy',
          'scope':'Exact old metric definitions for historical-table replay only; overlapping 200-HU groups and whole-cube Dice are not the new disjoint/ROI analysis'})
        meta['historical_metrics_sha256']=sha256(args.out/'historical_metrics.json')
        meta['elapsed_seconds']=time.perf_counter()-started
        meta['status']='complete_trace_no_parity_claim'
        write_json(args.out/'manifest.json',meta)
        print(json.dumps({'case_id':args.case_id,'status':meta['status'],'elapsed_seconds':meta['elapsed_seconds']}),flush=True)
    except Exception as e:
        meta['status']='incomplete';meta['error']=f'{type(e).__name__}: {e}';meta['elapsed_seconds']=time.perf_counter()-started
        write_json(args.out/'manifest.json',meta);raise


if __name__=='__main__': main()
