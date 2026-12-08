"""Historical metric definitions retained solely for direct archived-table replay.

These deliberately preserve the old overlapping soft/bone threshold at 200 HU,
whole-cube Dice and old fixed sampling seed. New corrected ROI metrics and
disjoint error strata are exported separately and must not be conflated.
"""
import numpy as np
from scipy import ndimage


def finite_json(value):
    if isinstance(value,dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value


def evaluate_historical(base,case_id,ct,mask,planes):
    valid=(mask!=0)&np.isfinite(ct);skull=valid&(ct>=200)
    regions={'full_valid':valid,'soft_tissue':valid&(ct>=-200)&(ct<=200),
      'skull_200':skull,'dense_bone_500':valid&(ct>=500),
      'bone_air_boundary':valid&(ndimage.binary_dilation(skull,iterations=2)^ndimage.binary_erosion(skull,iterations=2))}
    stack=np.stack([planes[f'plane{i}'] for i in range(3)])
    fused=np.median(stack,axis=0).astype(np.float32);fused[mask==0]=-1024.0
    disagreement=np.ptp(stack,axis=0).astype(np.float32)
    mad=np.median(np.abs(stack-fused),axis=0).astype(np.float32)
    disagreement[mask==0]=0.0;mad[mask==0]=0.0
    del stack
    rows=[]
    for name,prediction in [*planes.items(),('median_fusion',fused)]:
        row={'case_id':case_id,'anonymous_center':case_id[2],'prediction':name}
        for region_name,region in regions.items():row.update(base.metric_block(ct,prediction,region,region_name))
        row['bone_dice_200']=base.dice(ct>=200,prediction>=200)
        row['bone_dice_500']=base.dice(ct>=500,prediction>=500)
        row['slice_mean_ssim_clipped']=base.mean_slice_ssim(ct,prediction,valid)
        row['psnr_clipped_valid']=base.psnr(ct,prediction,valid)
        rows.append(row)
    error=np.abs(fused-ct)
    rho_r,p_r,n_r=base.qa_correlation(disagreement,error,valid)
    rho_m,p_m,n_m=base.qa_correlation(mad,error,valid)
    qa={'case_id':case_id,'center':case_id[2],
        'mean_range_hu':float(np.mean(disagreement[valid])),
        'p95_range_hu':float(np.percentile(disagreement[valid],95)),
        'mean_mad_hu':float(np.mean(mad[valid])),
        'spearman_range_vs_abs_error':rho_r,'spearman_range_p':p_r,'spearman_range_n':n_r,
        'spearman_mad_vs_abs_error':rho_m,'spearman_mad_p':p_m,'spearman_mad_n':n_m}
    return finite_json(rows),finite_json(qa)
