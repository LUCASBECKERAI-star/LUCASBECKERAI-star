#!/usr/bin/env python3
"""Describe preserved preprocessing from an INCOMPLETE real Slicer trace.

This never changes manifest status, compares ONNX predictions, applies numerical
tolerances, or issues a technical/clinical parity conclusion. ZIP arrays are
streamed one at a time; no large extracted copy is required.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_common import sha256, write_json
from compare_stages import difference, load_manifest, load_stage

STAGES = ['mri_native','mask_native','mri_n4','mri_crop','mri_resize','mri_pad',
          'mri_normalized','mask_crop','mask_resize','mask_pad']


def stream_sha(fileobj):
    h=hashlib.sha256()
    for b in iter(lambda:fileobj.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--slicer-zip',type=Path,required=True)
    ap.add_argument('--zip-sha256',required=True)
    ap.add_argument('--headless',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): ap.error('Refusing to overwrite an existing report')
    if sha256(args.slicer_zip)!=args.zip_sha256: raise ValueError('Provider ZIP SHA256 mismatch')
    h=load_manifest(args.headless)  # Complete headless trace is mandatory.
    with zipfile.ZipFile(args.slicer_zip) as z:
        names=z.namelist()
        if len(set(names))!=len(names): raise ValueError('Duplicate ZIP member names')
        internal={}
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            expected,name=line.split('  ',1)
            if name.startswith('/') or '..' in Path(name).parts: raise ValueError('Unsafe ZIP path')
            with z.open(name) as f: actual=stream_sha(f)
            if actual!=expected: raise ValueError(f'Internal ZIP hash mismatch: {name}')
            internal[name]=actual
        prefix='case_trace/trace/'
        s=json.loads(z.read(prefix+'manifest.json'))
        if s.get('status')!='incomplete': raise ValueError('Use compare_stages.py for a complete Slicer trace')
        if s['case_id']!=h['case_id'] or not s.get('model_sha256') or s['model_sha256']!=h.get('model_sha256'):
            raise ValueError('Case/checkpoint identity differs')
        for modality in ['mr','mask','ct']:
            a=s.get('inputs',{}).get(modality,{}).get('sha256')
            b=h.get('inputs',{}).get(modality,{}).get('sha256')
            if not a or a!=b: raise ValueError(f'Input identity differs: {modality}')

        def slicer_stage(name):
            desc=s['stages'][name];member=prefix+desc['path']
            if internal.get(member)!=desc['sha256']: raise ValueError(f'Stage manifest hash differs: {name}')
            with z.open(member) as f: arr=np.load(f,allow_pickle=False)
            if list(arr.shape)!=desc['shape'] or str(arr.dtype)!=desc['dtype']:
                raise ValueError(f'Stage shape/dtype differs: {name}')
            return arr

        rows={}
        for name in STAGES:
            if name not in s['stages'] or name not in h['stages']:
                rows[name]={'missing':True};continue
            a=slicer_stage(name);b=load_stage(args.headless,h,name)
            row={'all_voxels':difference(a,b)}
            if name.startswith('mri_'):
                suffix={'mri_native':'native','mri_n4':'native','mri_normalized':'pad'}.get(name,name[4:])
                mask=slicer_stage('mask_'+suffix)
                if mask.shape==a.shape==b.shape:
                    row['inside_slicer_nonzero_mask']=difference(a,b,region=mask!=0)
                del mask
            rows[name]=row
            del a,b
        log=z.read('case_trace/slicer_stdout_stderr.log').decode()
        fields={}
        for key,pattern in [('number_of_threads',r'(?m)^\s+Number of Threads:\s+(\d+)'),
                            ('number_of_work_units',r'(?m)^\s+Number of Work Units:\s+(\d+)'),
                            ('elapsed_n4_seconds',r'Elapsed ime:\s+([0-9.]+)')]:
            matches=re.findall(pattern,log)
            fields[key]=matches[-1] if matches else None
        fields['source']='Hash-verified actual Slicer CLI stdout, not inferred from requested environment'
        result={'status':'INCOMPLETE_SLICER_PREPROCESSING_DESCRIPTIVE_ONLY',
                'case_id':s['case_id'],'zip_sha256':args.zip_sha256,
                'internal_file_hashes_verified':len(internal),
                'slicer_manifest_status':s['status'],'headless_manifest_status':h['status'],
                'slicer_manifest_sha256':internal[prefix+'manifest.json'],
                'headless_manifest_sha256':sha256(args.headless/'manifest.json'),
                'input_and_checkpoint_identity_verified':True,'comparisons':rows,
                'actual_n4_cli_log_fields':fields,'onnx_prediction_comparison_performed':False,
                'numerical_tolerances_applied':False,'parity_adjudicated':False,
                'scope':'Descriptive preprocessing only from preserved failed run; full original inference still pending'}
    write_json(args.out,result)
    print(result['status'])


if __name__=='__main__': main()
