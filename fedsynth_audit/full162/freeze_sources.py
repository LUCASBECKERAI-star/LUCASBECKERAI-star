#!/usr/bin/env python3
"""Write a source snapshot after review; never opens or changes the release gate."""
import argparse
import json
from pathlib import Path
from cohort import sha256


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=Path,default=Path('.'));a=ap.parse_args()
    root=a.repo.resolve();paths=[];code=root/'fedsynth_audit/full162'
    for p in sorted(code.iterdir()):
        if p.is_file() and p.suffix in ('.py','.mjs','.json','.txt','.md') and p.name!='source_code_sha256.json': paths.append(p)
    for name in ('audit_common.py','requirements-inference.txt','vendor/headless/pilot.py','vendor/headless/pilot_area.py','vendor/headless/pilot_official.py'):
        paths.append(root/'fedsynth_audit/parity_stress'/name)
    paths.extend(root/'fedsynth_audit'/n for n in ('regionalqa/regional_qa.py','inspect_error_origin.py','native_geometry_audit.py','retry_fetch_wrapper.mjs','protocol/primary_162_frozen.csv'))
    paths.extend(root/'fedsynth_audit/regionalqa'/n for n in ('train_regional_qa.py','requirements-qa.txt','verify_aggregate_for_fit.py'))
    paths.append(root/'.github/workflows/fedsynth-full162-preserved.yml')
    record={p.relative_to(root).as_posix():sha256(p) for p in sorted(paths)}
    target=code/'source_code_sha256.json';target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'source_manifest_sha256':sha256(target),'files':len(record),'release_gate_changed':False},indent=2))


if __name__=='__main__':main()
