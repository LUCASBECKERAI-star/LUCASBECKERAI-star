#!/usr/bin/env python3
"""Read complete Slicer ZIP traces without extracting large arrays to disk.

Delegates all numerical comparisons, identity/complete-manifest gates, and
adjudication status to the existing compare_stages.compare function. Each ZIP
and each uncompressed array must pass its recorded SHA256 before use. Only the
original manifest bytes are copied into a temporary directory.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import compare_stages
from audit_common import sha256, write_json


class ArchivedTrace:
    def __init__(self,path,expected_sha256,stack):
        self.path=Path(path).resolve()
        if not expected_sha256 or sha256(self.path)!=expected_sha256:
            raise ValueError(f'Archive provider SHA256 mismatch or absent: {self.path}')
        self.expected_sha256=expected_sha256
        self.z=stack.enter_context(zipfile.ZipFile(self.path))
        names=self.z.namelist()
        if len(set(names))!=len(names):raise ValueError('Duplicate ZIP member names')
        choices=[n for n in ['case_trace/trace/manifest.json','manifest.json'] if n in names]
        if len(choices)!=1:raise ValueError('Expected exactly one supported trace manifest')
        self.member=choices[0];self.prefix=self.member[:-len('manifest.json')]
        self.directory=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='slicer_manifest_only_'))).resolve()
        data=self.z.read(self.member)
        (self.directory/'manifest.json').write_bytes(data)
        if 'SHA256SUMS.txt' in names:
            sums=dict(line.split('  ',1)[::-1] for line in self.z.read('SHA256SUMS.txt').decode().splitlines())
            if sums.get(self.member)!=hashlib.sha256(data).hexdigest():
                raise ValueError('Archived manifest internal SHA256 mismatch')

    def load(self,manifest,name):
        desc=manifest['stages'][name]
        relative=desc['path']
        if Path(relative).name!=relative:raise ValueError('Stage path is not a single safe filename')
        member=self.prefix+relative
        h=hashlib.sha256()
        with self.z.open(member) as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        if h.hexdigest()!=desc['sha256']:raise ValueError(f'Archived stage SHA256 mismatch: {name}')
        with self.z.open(member) as f:array=np.load(f,allow_pickle=False)
        if list(array.shape)!=desc['shape'] or str(array.dtype)!=desc['dtype']:
            raise ValueError(f'Archived stage shape/dtype mismatch: {name}')
        return array


def compare_sources(a,b,a_sha256=None,b_sha256=None,policy=None):
    with ExitStack() as stack:
        sources={};paths=[];provenance=[]
        for path,expected in [(a,a_sha256),(b,b_sha256)]:
            path=Path(path).resolve()
            if path.is_file():
                source=ArchivedTrace(path,expected,stack)
                sources[source.directory]=source
                paths.append(source.directory)
                provenance.append({'kind':'zip_stream','path':str(path),'sha256':expected,
                                   'only_manifest_extracted':True})
            else:
                paths.append(path)
                provenance.append({'kind':'existing_directory','path':str(path)})
        def loader(directory,manifest,name):
            source=sources.get(Path(directory).resolve())
            return source.load(manifest,name) if source else compare_stages.load_stage(directory,manifest,name)
        result=compare_stages.compare(paths[0],paths[1],policy,stage_loader=loader)
        result['storage_inputs']=provenance
        result['comparison_implementation_sha256']=sha256(Path(compare_stages.__file__))
        return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--a',type=Path,required=True)
    ap.add_argument('--b',type=Path,required=True)
    ap.add_argument('--a-sha256')
    ap.add_argument('--b-sha256')
    ap.add_argument('--policy',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():ap.error('Refusing to overwrite an existing comparison')
    policy=json.loads(args.policy.read_text()) if args.policy else None
    result=compare_sources(args.a,args.b,args.a_sha256,args.b_sha256,policy)
    write_json(args.out,result)
    print(result['status'])


if __name__=='__main__':main()
