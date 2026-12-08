#!/usr/bin/env python3
"""Verify fetched original bytes, gzip CRC and NIfTI payload; preserve partial status."""
from __future__ import annotations
import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def verify_nifti(path):
    # Reading through EOF also checks the gzip member CRC and decompressed length.
    with gzip.open(path,'rb') as f:
        header=f.read(352); n=len(header)
        for b in iter(lambda:f.read(1024*1024),b''): n+=len(b)
    if len(header)<352: raise ValueError('NIfTI header truncated')
    endian='<' if struct.unpack_from('<i',header,0)[0]==348 else '>'
    if struct.unpack_from(endian+'i',header,0)[0]!=348 or header[344:348]!=b'n+1\x00':
        raise ValueError('Expected single-file NIfTI-1')
    dims=struct.unpack_from(endian+'8h',header,40)
    datatype,bitpix=struct.unpack_from(endian+'2h',header,70)
    offset=struct.unpack_from(endian+'f',header,108)[0]
    pixdim=struct.unpack_from(endian+'8f',header,76)
    if dims[0]!=3 or min(dims[1:4])<=0 or bitpix not in (8,16,32,64):
        raise ValueError('Expected valid scalar three-dimensional volume')
    if not math.isfinite(offset) or offset<352 or offset!=int(offset): raise ValueError('Invalid data offset')
    expected=int(offset)+math.prod(dims[1:4])*bitpix//8
    if n<expected: raise ValueError(f'Truncated image data: {n} < {expected}')
    return {'size_xyz':list(dims[1:4]),'spacing_xyz_header':list(pixdim[1:4]),
            'datatype_code':datatype,'bitpix':bitpix,'decompressed_bytes':n,
            'required_payload_end':expected,'gzip_crc_valid':True,'nifti_payload_present':True}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--case-ids',nargs='+',required=True)
    ap.add_argument('--extraction-outcome',default='unknown')
    args=ap.parse_args(argv);root=args.root;root.mkdir(parents=True,exist_ok=True)
    if len(set(args.case_ids))!=len(args.case_ids) or any(not re.fullmatch(r'1B[ABC]\d{3}',c) for c in args.case_ids):
        ap.error('Invalid or duplicate IDs')
    expected={f'{c}/{f}.nii.gz' for c in args.case_ids for f in ('mr','ct','mask')}
    receipt_path=root/'extraction_manifest.json'; errors=[]
    try: receipt=json.loads(receipt_path.read_text())
    except Exception as e: receipt={};errors.append('Missing or invalid extraction receipt: '+str(e))
    entries={e['path']:e for e in receipt.get('manifest',[])}
    if len(entries)!=len(receipt.get('manifest',[])): errors.append('Duplicate extraction member receipt')
    actual={p.relative_to(root).as_posix() for p in root.glob('*/*.nii.gz')}
    files=[]
    for name in sorted(actual):
        p=root/name; record={'path':name,'bytes':p.stat().st_size,'sha256':sha256(p),'valid':False}
        try:
            if name not in expected: raise ValueError('Unexpected original image')
            source=entries.get(name,{})
            if source.get('sha256')!=record['sha256'] or source.get('bytes')!=record['bytes']:
                raise ValueError('Member receipt hash or size mismatch')
            if source.get('crc_verified_before_write') is not True: raise ValueError('ZIP member CRC receipt missing')
            record.update(verify_nifti(p));record['archive_member']=source['member'];record['valid']=True
        except Exception as e: record['error']=str(e);errors.append(name+': '+str(e))
        files.append(record)
    if receipt.get('expected_case_ids')!=args.case_ids: errors.append('Extraction selection differs from requested order')
    if receipt.get('status')!='complete': errors.append('Extractor did not complete')
    if args.extraction_outcome!='success': errors.append('Extraction step did not report success')
    if actual!=expected: errors.append('Original input set is incomplete or unexpected')
    if set(entries)!=expected: errors.append('Extraction member receipt set differs from requested originals')
    status='complete' if not errors and all(f['valid'] for f in files) else 'incomplete'
    record={'restoration_status':status,'extraction_outcome':args.extraction_outcome,
      'expected_case_ids':args.case_ids,'missing_files':sorted(expected-actual),
      'unexpected_files':sorted(actual-expected),'errors':errors,'files':files,
      'source_archive':receipt.get('archive'),'source_archive_expected_bytes':receipt.get('archive_bytes'),
      'source_archive_full_checksum_recomputed':False,
      'member_hashes_are_first_acquisition_receipts_not_external_reference_hashes':True,
      'cohort_manifest_sha256':receipt.get('cohort_manifest_sha256'),
      'source_extractor_sha256':receipt.get('source_extractor_sha256'),
      'source_retry_wrapper_sha256':receipt.get('source_retry_wrapper_sha256'),
      'verifier_sha256':sha256(Path(__file__)),
      'run_id':os.environ.get('GITHUB_RUN_ID'),'commit':os.environ.get('GITHUB_SHA'),
      'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'inference_performed':False}
    (root/'restoration_status.json').write_text(json.dumps(record,indent=2)+'\n')
    payloads=sorted(p for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
    (root/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(root).as_posix()}\n' for p in payloads))
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:f.write('restoration_status='+status+'\n')
    print(json.dumps({'status':status,'files':len(files),'errors':errors},indent=2))
    return 0 if status=='complete' else 1


if __name__=='__main__': raise SystemExit(main())
