#!/usr/bin/env python3
"""Export the twelve existing CT-free features; no feature selection or fitting."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from regionalqa.regional_qa import REGIONAL_FEATURES,VERSION,runtime_features,metric_block,clean_json


def export_runtime_row(case,condition,planes,mask,ct,fused,endpoints):
    # This is the existing feature extractor, called without the reference CT.
    features=runtime_features(np.stack([planes[f'plane{i}'] for i in range(3)]),mask)
    if list(features)!=REGIONAL_FEATURES:
        raise ValueError('The frozen twelve-feature runtime schema changed')
    full=metric_block(ct,fused,mask!=0)
    bone=metric_block(ct,fused,(mask!=0)&(ct>=200))
    for metric,block in [('full',full),('bone_ge200',bone)]:
        actual=block['mae_hu'] if block['n_voxels'] else None
        if actual!=endpoints[metric+'_mae_hu'] or block['n_voxels']!=endpoints[metric+'_n']:
            raise ValueError('QA target differs from the original fixed-ROI stress endpoint')
    row={**case,'condition':condition,**features,
         'full_mae_hu':full['mae_hu'],'bone_mae_hu':bone['mae_hu'],
         'full_n':full['n_voxels'],'bone_n':bone['n_voxels']}
    return clean_json(row)
