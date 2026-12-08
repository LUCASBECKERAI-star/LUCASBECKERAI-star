"""Apply preserved scalar-model parameters. This module has no fitting operation."""
from __future__ import annotations
import hashlib
import json
import math
import numpy as np


def finite_number(value,label,nonnegative=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or (nonnegative and value<0):
        raise ValueError('Invalid numerical model parameter: '+label)
    return float(value)


def verify_models(records,primary_map,protocol):
    expected={(target,model,center) for target in protocol['target_order'] for model in protocol['feature_groups'] for center in sorted(set(primary_map.values()))}
    if len(records)!=len(expected):raise ValueError('Incomplete exported LOCO model set')
    result={}
    for record in records:
        key=(record.get('target'),record.get('model'),record.get('heldout_center'))
        if key not in expected or key in result:raise ValueError('Unexpected or duplicate target/model/heldout fold')
        target,model,heldout=key;names=protocol['feature_groups'][model]
        if record.get('feature_names')!=names:raise ValueError('Exported model feature order differs from the frozen whitelist')
        train=record.get('train_case_ids');wanted={case for case,center in primary_map.items() if center!=heldout}
        if not isinstance(train,list) or len(train)!=len(set(train)) or set(train)!=wanted:
            raise ValueError('LOCO training IDs include a held-out center, omit cases, or differ from the frozen primary set')
        if record.get('n_train')!=len(wanted) or record.get('n_test')!=sum(c==heldout for c in primary_map.values()):
            raise ValueError('LOCO train/test counts differ from the frozen centers')
        finite_number(record.get('train_target_median'),'train_target_median',True)
        if record.get('alpha')!=protocol['ridge_alpha'] or record.get('prediction_clipping')!=protocol['prediction_clipping']:
            raise ValueError('Changed ridge alpha or prediction clipping')
        if names:
            medians=record.get('imputer_medians',{})
            if set(medians)!=set(names):raise ValueError('Missing original training imputation parameter')
            for name in names:finite_number(medians[name],name+' median',True)
            for key2 in ('scaler_mean_after_log1p','scaler_scale_after_log1p','ridge_coefficients'):
                values=record.get(key2)
                if not isinstance(values,list) or len(values)!=len(names):raise ValueError('Missing original scaler/coefficient parameter: '+key2)
                for value in values:finite_number(value,key2)
            if any(v<=0 for v in record['scaler_scale_after_log1p']):raise ValueError('Invalid original positive scaler scale')
            finite_number(record.get('ridge_intercept'),'ridge_intercept')
            counts=record.get('training_missing_counts',{})
            if set(counts)!=set(names) or any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<=len(wanted) for v in counts.values()):
                raise ValueError('Invalid original training missingness audit')
            all_missing=record.get('all_missing_training_features_filled_zero')
            if not isinstance(all_missing,list) or len(set(all_missing))!=len(all_missing) or set(all_missing)!={n for n in names if counts[n]==len(wanted)}:
                raise ValueError('All-missing training feature audit differs')
            if any(medians[n]!=0 for n in all_missing):raise ValueError('Original all-missing training fill must remain zero')
        result[key]=record
    if set(result)!=expected:raise ValueError('Missing LOCO folds')
    return result


def parameter_digest(record):
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def predict_rows(record,feature_rows):
    """Never read a CT target; preserve original imputation/log/scaler/Ridge/clipping."""
    names=record['feature_names']
    if not names:
        raw=np.full(len(feature_rows),record['train_target_median'],dtype=np.float64)
    else:
        x=np.array([[np.nan if row[name] is None else row[name] for name in names] for row in feature_rows],dtype=np.float64)
        if np.isinf(x).any() or np.any(x[np.isfinite(x)]<0):raise ValueError('Invalid CT-free runtime features')
        medians=np.array([record['imputer_medians'][name] for name in names],dtype=np.float64)
        logged=np.log1p(np.where(np.isnan(x),medians,x))
        standardized=(logged-np.array(record['scaler_mean_after_log1p'],dtype=np.float64))/np.array(record['scaler_scale_after_log1p'],dtype=np.float64)
        raw=standardized@np.array(record['ridge_coefficients'],dtype=np.float64)+record['ridge_intercept']
    if not np.isfinite(raw).all():raise ValueError('Nonfinite frozen-model predictions')
    return np.maximum(raw,0),raw


def replay_primary(models,features,stored,protocol):
    """Reproduce all stored primary predictions from serialized parameters, no fit."""
    by_id={r['case_id']:r for r in features}
    wanted={(case,target,model) for case in by_id for target in protocol['target_order'] for model in protocol['feature_groups']}
    observed={}
    for row in stored:
        key=(row['case_id'],row['target'],row['model'])
        if key not in wanted or key in observed or row.get('status')!='ok' or row.get('failure','')!='':
            raise ValueError('Incomplete or duplicate stored primary prediction')
        if row['center']!=by_id[row['case_id']]['center']:raise ValueError('Stored primary prediction has wrong held-out center')
        observed[key]=row
    if set(observed)!=wanted:raise ValueError('Primary parameter replay lacks original predictions')
    atol=protocol['parameter_replay_numerical_check']['absolute_tolerance_hu'];rtol=protocol['parameter_replay_numerical_check']['relative_tolerance']
    checks=[]
    for (target,model,center),record in models.items():
        rows=sorted((r for r in features if r['center']==center),key=lambda r:r['case_id'])
        prediction,raw=predict_rows(record,rows)
        for row,value,unclipped in zip(rows,prediction,raw):
            old=observed[(row['case_id'],target,model)]
            values={name:float(old[name]) for name in ('observed_mae_hu','predicted_mae_hu','raw_predicted_mae_hu','absolute_prediction_error_hu')}
            if not all(math.isfinite(v) for v in values.values()):raise ValueError('Nonfinite original LOCO prediction')
            actual=row[target];signed=float(value)-actual;absolute=abs(signed)
            pairs=[(actual,values['observed_mae_hu']),(float(value),values['predicted_mae_hu']),
                   (float(unclipped),values['raw_predicted_mae_hu']),(absolute,values['absolute_prediction_error_hu'])]
            if any(not math.isclose(a,b,abs_tol=atol,rel_tol=rtol) for a,b in pairs):
                raise ValueError('Serialized parameter replay differs from original LOCO outputs; no tolerance adaptation')
            checks.append({'case_id':row['case_id'],'center':center,'target':target,'model':model,
              'raw_prediction_difference_hu':float(unclipped)-values['raw_predicted_mae_hu'],
              'clipped_prediction_difference_hu':float(value)-values['predicted_mae_hu'],
              'observed_target_difference_hu':actual-values['observed_mae_hu'],
              'model_parameter_record_sha256':parameter_digest(record),'within_fixed_software_tolerance':True})
    return checks
