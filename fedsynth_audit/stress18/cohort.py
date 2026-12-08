"""The fixed stress subset has 12 primary-overlap and six sensitivity cases."""
from __future__ import annotations
import csv
import hashlib
from pathlib import Path

STRESS_SHA256='ebdbdff57609741515d6d815475936e444d610932b2792341b4b2b5898dc6fcc'
PRIMARY_SHA256='f62caa913a744e91fa4c5cb205c13054e56c5b18d3be1e1d4988eeb59ba7b437'
MODEL_SHA256='52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda'
CONDITIONS=('baseline','background_zero','noise_0.03','noise_0.06',
            'blur_filter_only','blur_filter_then_zero','blur_filter_restore_background',
            'downup_filter_only','downup_filter_then_zero','downup_filter_restore_background')
CONTRASTS=('background_only','noise_0.03_vs_baseline','noise_0.06_vs_baseline')+tuple(f'{label}_{suffix}' for label in ('blur','downup') for suffix in (
    'filter_total','filter_with_outside_fixed','added_zero_after_filter','filter_effect_with_zero_background',
    'historical_mixed_background_contrast','zero_vs_original_background_with_filter',
    'filter_zero_interaction_fixed_background_levels','outside_filtering_with_inside_fixed'))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def load_cohort(stress,primary):
    if sha256(stress)!=STRESS_SHA256 or sha256(primary)!=PRIMARY_SHA256:
        raise ValueError('Frozen stress or primary manifest SHA256 mismatch')
    with Path(primary).open(newline='') as f:primary_rows=list(csv.DictReader(f))
    primary_ids={r['case_id'] for r in primary_rows}
    if len(primary_rows)!=162 or len(primary_ids)!=162:raise ValueError('Primary cohort identity mismatch')
    with Path(stress).open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['case_id','center','in_primary_162']:raise ValueError('Stress cohort schema mismatch')
        source=list(reader)
    rows=[]
    for row in source:
        case=row['case_id'];flag=row['in_primary_162']
        if flag not in ('True','False') or (case in primary_ids)!=(flag=='True') or row['center']!=case[2]:
            raise ValueError('Stress case role/center differs from primary identity')
        rows.append({'case_id':case,'center':row['center'],'in_primary_162':flag=='True',
                     'cohort_role':'primary_overlap' if flag=='True' else 'additional_sensitivity'})
    if len(rows)!=18 or len({r['case_id'] for r in rows})!=18 or sum(r['in_primary_162'] for r in rows)!=12:
        raise ValueError('Exactly 18 stress cases, of which exactly 12 primary-overlap, required')
    if any(sum(r['center']==c for r in rows)!=6 for c in ('A','B','C')):raise ValueError('Expected six stress cases per center')
    if {r['case_id'] for r in rows if not r['in_primary_162']}!={'1BC001','1BC004','1BC006','1BC007','1BC008','1BC009'}:
        raise ValueError('Changed additional sensitivity cases')
    return rows


def get_case(stress,primary,case_id):
    matches=[r for r in load_cohort(stress,primary) if r['case_id']==case_id]
    if len(matches)!=1:raise ValueError('Case is outside the frozen stress18 cohort')
    return matches[0]
