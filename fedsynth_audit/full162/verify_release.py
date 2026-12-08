#!/usr/bin/env python3
"""Explicit technical gate: this preparation cannot automatically launch 162 cases."""
import argparse
import json
from pathlib import Path

from cohort import load_frozen,sha256,PRIMARY_SHA256


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path('.'))
    a=ap.parse_args();repo=a.repo.resolve()
    gate_path=repo/'fedsynth_audit/protocol/full162_release_gate.json'
    gate=json.loads(gate_path.read_text())
    if gate.get('status')!='APPROVED_FOR_FROZEN_TECHNICAL_REPLAY':
        raise SystemExit('162-case replay remains blocked pending direct Slicer review; no scientific inference launched')
    if gate.get('primary_manifest_sha256')!=PRIMARY_SHA256: raise SystemExit('Release cohort mismatch')
    decision=gate.get('parity_review_record',{})
    if not decision.get('path') or not decision.get('sha256'): raise SystemExit('Missing concrete parity adjudication record')
    record=(repo/decision['path']).resolve()
    if repo not in record.parents or sha256(record)!=decision['sha256']: raise SystemExit('Parity review record mismatch')
    manifest=repo/'fedsynth_audit/full162/source_code_sha256.json'
    if gate.get('reviewed_source_manifest_sha256')!=sha256(manifest): raise SystemExit('Reviewed source manifest mismatch')
    files=json.loads(manifest.read_text())
    for name,want in files.items():
        p=(repo/name).resolve()
        if repo not in p.parents or sha256(p)!=want: raise SystemExit('Reviewed source changed: '+name)
    load_frozen(repo/'fedsynth_audit/protocol/primary_162_frozen.csv',repo/'fedsynth_audit/full162/cohort_lock.json')
    print('Technical replay release and all reviewed sources verified; no clinical validity claim')


if __name__=='__main__':main()
