#!/usr/bin/env python3
"""Verify the two preselected transform-coverage cases against observed pins."""
import argparse
import json
from pathlib import Path
from verify_job_inputs import sha256


def verify(root):
    root=Path(root)
    pins=json.loads((Path(__file__).parent/'resize_input_pins.json').read_text())
    status=json.loads((root/'restoration_status.json').read_text())
    extraction=json.loads((root/'extraction_manifest.json').read_text())
    if status.get('restoration_status')!='complete' or extraction.get('status')!='complete':
        raise ValueError('Resize original restoration is incomplete')
    if str(status.get('run_id'))!=pins['source_run_id'] or str(extraction.get('run_id'))!=pins['source_run_id']:
        raise ValueError('Unexpected resize input source run')
    if sorted(status['expected_case_ids'])!=['1BB152','1BC022']:
        raise ValueError('Unexpected case selection')
    recorded={r['path']:r for r in status['files']}
    extracted={r['path']:r for r in extraction['manifest']}
    expected={r['path']:r for r in pins['files']}
    present={p.relative_to(root).as_posix() for p in root.glob('*/*.nii.gz')}
    if present!=set(expected): raise ValueError('Unexpected resize file inventory')
    verified=[]
    for relative,pin in expected.items():
        p=root/relative;actual=sha256(p)
        if actual!=pin['sha256'] or p.stat().st_size!=pin['bytes']:
            raise ValueError(f'Observed input identity changed: {relative}')
        if actual!=recorded[relative]['sha256'] or actual!=extracted[relative]['sha256']:
            raise ValueError(f'Receipt identity differs: {relative}')
        if not extracted[relative].get('crc_verified_before_write'):
            raise ValueError(f'Archive-member CRC was not verified: {relative}')
        if not all(recorded[relative].get(k) for k in ['valid','gzip_crc_valid','nifti_payload_present']):
            raise ValueError(f'Incomplete NIfTI/Gzip verification: {relative}')
        verified.append(pin)
    return {'status':'ALL_SIX_RESIZE_ORIGINAL_INPUT_HASHES_VERIFIED',
            'source_run_id':pins['source_run_id'],'files':verified,
            'selection_basis':'Predeclared transform coverage: 1BB152 z-axis resize; 1BC022 x-axis resize after y crop',
            'pins_are_observed_first_acquisition_hashes':True,
            'restoration_receipt_sha256':sha256(root/'restoration_status.json'),
            'extraction_receipt_sha256':sha256(root/'extraction_manifest.json'),
            'inference_performed_by_this_check':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--originals',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():ap.error('Refusing to overwrite an existing receipt')
    result=verify(args.originals)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(result['status'])


if __name__=='__main__':main()
