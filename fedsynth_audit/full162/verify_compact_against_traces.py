#!/usr/bin/env python3
"""Compare compact transforms to real completed traces; no new model inference."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from run_compact_case import compact_model_arrays,AUDIT_ROOT
sys.path.insert(0,str(AUDIT_ROOT/'parity_stress/vendor/headless'))
import pilot_official as po
from cohort import sha256


def load_stage(root,meta,name):
    item=meta['stages'][name];path=root/item['path']
    if sha256(path)!=item['sha256']: raise ValueError('Source trace stage hash mismatch')
    return np.load(path,mmap_mode='r',allow_pickle=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--traces',type=Path,nargs='+',required=True)
    ap.add_argument('--case-ids',nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();rows=[]
    for case in a.case_ids:
        candidates=[root/case for root in a.traces if (root/case/'manifest.json').exists()]
        if len(candidates)!=1: raise ValueError('Ambiguous or missing real trace '+case)
        root=candidates[0];meta=json.loads((root/'manifest.json').read_text())
        if meta['status']!='complete_trace_no_parity_claim' or meta['case_id']!=case: raise ValueError('Real trace is not complete')
        for name,want in meta['source_files_sha256'].items():
            if sha256(AUDIT_ROOT/'parity_stress/vendor/headless'/name)!=want: raise ValueError('Archived function source mismatch')
        base=po.pa._pilot;tfm=base.Transform(**{k:tuple(v) for k,v in meta['array_transform'].items()})
        new=compact_model_arrays(base,load_stage(root,meta,'mri_n4'),load_stage(root,meta,'ct_aligned_native'),load_stage(root,meta,'mask_native'),tfm)
        for label,actual,stage in zip(('mr','ct','mask'),new,('mri_normalized','ct_pad','mask_pad')):
            expected=load_stage(root,meta,stage)
            exact=bool(actual.dtype==expected.dtype==np.float32 and np.array_equal(actual,expected))
            rows.append({'case_id':case,'quantity':label,'exact_float32_match':exact,'shape':list(actual.shape),
                         'reference_stage_sha256':meta['stages'][stage]['sha256'],
                         'downsampling_required':any(x!=y for x,y in zip(tfm.crop_shape,tfm.resized_shape))})
            if not exact: raise ValueError(f'Compact preprocessing differs for {case} {label}')
        del new
    result={'comparison':'compact preprocessing versus real completed headless stages',
      'n_cases':len(a.case_ids),'all_exact':all(r['exact_float32_match'] for r in rows),
      'worker_sha256':sha256(Path(__file__).with_name('run_compact_case.py')),
      'n4_recomputed':False,'onnx_inference_recomputed':False,'Slicer_parity_claim':False,'comparisons':rows}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('n_cases','all_exact','n4_recomputed','onnx_inference_recomputed')},indent=2))


if __name__=='__main__':main()
