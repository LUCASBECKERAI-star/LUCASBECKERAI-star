#!/usr/bin/env python3
"""Use established CRC/NIfTI checks, retaining the separate stress cohort role."""
import argparse
import json
import os
from pathlib import Path
import sys

from cohort import get_case,sha256,STRESS_SHA256,PRIMARY_SHA256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--case-id',required=True)
    ap.add_argument('--stress-manifest',type=Path,required=True);ap.add_argument('--primary-manifest',type=Path,required=True)
    ap.add_argument('--extraction-outcome',required=True)
    a=ap.parse_args();case=get_case(a.stress_manifest,a.primary_manifest,a.case_id)
    # Import the already reviewed generic byte/gzip/NIfTI verifier, never the
    # primary-only cohort loader or primary extractor.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'full162'))
    import verify_restoration
    output_path=os.environ.pop('GITHUB_OUTPUT',None)
    try:
        result=verify_restoration.main(['--root',str(a.root),'--case-ids',a.case_id,'--extraction-outcome',a.extraction_outcome])
    finally:
        if output_path is not None:os.environ['GITHUB_OUTPUT']=output_path
    status_path=a.root/'restoration_status.json';record=json.loads(status_path.read_text())
    extraction_path=a.root/'extraction_manifest.json'
    extraction=json.loads(extraction_path.read_text()) if extraction_path.exists() else {}
    role_ok=(extraction.get('cohort_manifest_sha256')==STRESS_SHA256 and
             extraction.get('primary_manifest_sha256')==PRIMARY_SHA256 and
             extraction.get('expected_case_ids')==[a.case_id] and
             len(extraction.get('selected',[]))==1 and
             all(extraction['selected'][0].get(k)==v for k,v in case.items()) and
             all(all(item.get(k)==v for k,v in case.items()) for item in extraction.get('manifest',[])))
    if not role_ok:
        record['restoration_status']='incomplete';record['errors'].append('Stress cohort/role receipt mismatch');result=1
    record.update(stress_cohort_manifest_sha256=STRESS_SHA256,primary_cohort_manifest_sha256=PRIMARY_SHA256,
                  study_role=case,stress_role_verifier_sha256=sha256(__file__))
    status_path.write_text(json.dumps(record,indent=2)+'\n')
    files=sorted(p for p in a.root.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt')
    (a.root/'SHA256SUMS.txt').write_text(''.join(f'{sha256(p)}  {p.relative_to(a.root).as_posix()}\n' for p in files))
    if os.environ.get('GITHUB_OUTPUT'):
        with open(os.environ['GITHUB_OUTPUT'],'a') as f:f.write('restoration_status='+record['restoration_status']+'\n')
    print(json.dumps({'stress_originals_status':record['restoration_status'],'case_id':a.case_id,'cohort_role':case['cohort_role']}))
    return result


if __name__=='__main__':raise SystemExit(main())
