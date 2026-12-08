#!/usr/bin/env python3
"""Preserve one small lossless original-input artifact per fixed case, including failures."""
import argparse
import json
from pathlib import Path
import shutil

from cohort import get_chunk,sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--cohort',type=Path,required=True);ap.add_argument('--batch',required=True)
    a=ap.parse_args();chunk=get_chunk(a.cohort,a.batch)
    receipt=a.data/'restoration_status.json'
    data=json.loads(receipt.read_text()) if receipt.exists() else {}
    entries={f['path']:f for f in data.get('files',[])}
    for case in chunk['case_ids']:
        root=a.out/case;root.mkdir(parents=True,exist_ok=False);files=[]
        for kind in ('mr','ct','mask'):
            name=f'{case}/{kind}.nii.gz';source=a.data/name
            if not source.exists():continue
            target=root/name;target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
            digest=sha256(target);entry=entries.get(name,{})
            valid=bool(entry.get('valid') and entry.get('sha256')==digest and entry.get('bytes')==target.stat().st_size)
            files.append({'path':name,'sha256':digest,'bytes':target.stat().st_size,
                          'verified_against_acquisition_receipt':valid,'archive_member':entry.get('archive_member')})
        status='complete_case_originals' if len(files)==3 and all(f['verified_against_acquisition_receipt'] for f in files) else 'incomplete_case_originals'
        record={'case_id':case,'center':case[2],'status':status,'batch':a.batch,'files':files,
                'source_batch_restoration_status':data.get('restoration_status'),
                'source_batch_receipt_sha256':sha256(receipt) if receipt.exists() else None,
                'source_acquisition_run_id':data.get('run_id'),'source_acquisition_commit':data.get('commit'),
                'original_nii_bytes_unchanged':True,'notes':'This artifact is one case component; the full batch acquisition receipt is retained in the summary artifact.'}
        (root/'original_case_provenance.json').write_text(json.dumps(record,indent=2)+'\n')
        payloads=sorted(p for p in root.rglob('*') if p.is_file())
        (root/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(root).as_posix()}\n' for p in payloads))


if __name__=='__main__':main()
