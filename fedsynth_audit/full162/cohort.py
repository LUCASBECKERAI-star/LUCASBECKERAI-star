"""Frozen cohort identity; absence or mismatch is a failed run, never exclusion."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

PRIMARY_SHA256='f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def load_frozen(path,lock_path=None):
    path=Path(path)
    if sha256(path)!=PRIMARY_SHA256: raise ValueError('Frozen primary manifest hash mismatch')
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['case_id','center','cohort_role']: raise ValueError('Unexpected frozen cohort schema')
        rows=list(reader)
    ids=[r['case_id'] for r in rows]
    if len(ids)!=162 or len(set(ids))!=162: raise ValueError('Exactly 162 unique primary IDs required')
    if any(r['cohort_role']!='primary_162_frozen' or r['case_id'][2]!=r['center'] for r in rows):
        raise ValueError('Unexpected role or center')
    if {c:sum(r['center']==c for r in rows) for c in ('A','B','C')}!={'A':54,'B':54,'C':54}:
        raise ValueError('Exactly 54 cases in each of A, B and C required')
    lock=json.loads(Path(lock_path or Path(__file__).with_name('cohort_lock.json')).read_text())
    if lock['manifest_sha256']!=PRIMARY_SHA256 or lock['n_cases']!=162 or lock['cases_per_job']!=6 or lock['max_parallel_jobs']!=2:
        raise ValueError('Unexpected lock constants')
    chunks=lock['chunks']; flattened=[c for chunk in chunks for c in chunk['case_ids']]
    if len(chunks)!=27 or len({chunk['batch'] for chunk in chunks})!=27 or flattened!=ids:
        raise ValueError('Chunk order/content differs from exact primary manifest')
    for chunk in chunks:
        if len(chunk['case_ids'])!=6 or any(c[2]!=chunk['center'] for c in chunk['case_ids']):
            raise ValueError('Invalid center-specific six-case chunk')
    return rows,lock


def get_chunk(path,batch,lock_path=None):
    rows,lock=load_frozen(path,lock_path)
    chunks=[c for c in lock['chunks'] if c['batch']==batch]
    if len(chunks)!=1: raise ValueError('Unknown batch')
    return chunks[0]
