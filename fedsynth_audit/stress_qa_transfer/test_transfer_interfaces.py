#!/usr/bin/env python3
"""Small software-only parameter/identity checks; no clinical fixtures or fits."""
from __future__ import annotations
import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np
from artifact_inputs import VerifiedArchive,bytes_sha,select_inventory
from models import predict_rows,verify_models
from evaluate import make_predictions,make_prediction_contrasts,contrast_specification

HERE=Path(__file__).resolve().parent
PROTOCOL=json.loads((HERE/'protocol.json').read_text())
sys.path.insert(0,str(HERE.parent/'parity_stress'))
from run_stress import paired_contrasts


def model_fixture():
    primary={f'SOFTWARE_TEST_{center}_{i}':center for center in 'ABC' for i in range(6)}
    records=[]
    for target in PROTOCOL['target_order']:
        for model,names in PROTOCOL['feature_groups'].items():
            for center in 'ABC':
                train=[case for case,c in primary.items() if c!=center]
                record={'target':target,'model':model,'heldout_center':center,'n_train':12,'n_test':6,
                  'feature_names':names,'train_case_ids':train,'train_target_median':15.,'alpha':1.,
                  'prediction_clipping':'max(0, raw_prediction)'}
                if names:
                    record.update(imputer_medians={name:.5 for name in names},
                      scaler_mean_after_log1p=[.2]*len(names),scaler_scale_after_log1p=[2.]*len(names),
                      ridge_coefficients=[(-1.)**i for i in range(len(names))],ridge_intercept=-.3,
                      training_missing_counts={name:0 for name in names},all_missing_training_features_filled_zero=[])
                records.append(record)
    return primary,records


class FrozenTransferTests(unittest.TestCase):
    def test_serialized_parameters_match_original_predict_without_any_fit(self):
        # Reconstruct a small software model in both interfaces. Neither path fits.
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        sys.path.insert(0,str(HERE.parent/'regionalqa'))
        from train_regional_qa import FixedQAModel
        _,records=model_fixture();record=next(r for r in records if r['model']=='regional12')
        rows=[{name:float(i+1) for i,name in enumerate(record['feature_names'])} for _ in range(3)]
        rows[1]['pred_low_mean_range_hu']=None
        reference=FixedQAModel(record['feature_names']);reference.audit=record
        reference.medians=np.array([record['imputer_medians'][name] for name in record['feature_names']])
        reference.scaler=StandardScaler();reference.scaler.mean_=np.array(record['scaler_mean_after_log1p'])
        reference.scaler.scale_=np.array(record['scaler_scale_after_log1p']);reference.scaler.n_features_in_=12
        reference.model=Ridge(alpha=1.);reference.model.coef_=np.array(record['ridge_coefficients'])
        reference.model.intercept_=record['ridge_intercept'];reference.model.n_features_in_=12
        old,old_raw=reference.predict(pd.DataFrame(rows));new,new_raw=predict_rows(record,rows)
        np.testing.assert_array_equal(old_raw,new_raw);np.testing.assert_array_equal(old,new)
        self.assertTrue(np.all(new>=0));self.assertTrue(np.any(new_raw<0))

    def test_reference_ct_targets_cannot_change_predictions(self):
        _,records=model_fixture();record=next(r for r in records if r['model']=='mean_range_alone')
        a=[{'mean_range_hu':4.,'bone_mae_hu':20.,'full_mae_hu':40.}]
        b=[{'mean_range_hu':4.,'bone_mae_hu':900.,'full_mae_hu':None}]
        np.testing.assert_array_equal(predict_rows(record,a)[0],predict_rows(record,b)[0])
        np.testing.assert_array_equal(predict_rows(record,a)[1],predict_rows(record,b)[1])

    def test_model_with_heldout_center_in_training_is_rejected(self):
        primary,records=model_fixture();records[0]['train_case_ids'][0]='SOFTWARE_TEST_A_0'
        with self.assertRaisesRegex(ValueError,'training IDs'):verify_models(records,primary,PROTOCOL)

    def test_missing_original_scaler_or_fold_is_rejected(self):
        primary,records=model_fixture()
        with self.assertRaisesRegex(ValueError,'Incomplete'):verify_models(records[:-1],primary,PROTOCOL)
        record=next(r for r in records if r['feature_names']);record.pop('scaler_scale_after_log1p')
        with self.assertRaisesRegex(ValueError,'scaler'):verify_models(records,primary,PROTOCOL)

    def test_every_case_arm_model_and_existing_contrast_is_retained(self):
        primary,records=model_fixture();models=verify_models(records,primary,PROTOCOL);features=[]
        for case,center in primary.items():
            for i,condition in enumerate(PROTOCOL['conditions']):
                row={'case_id':case,'center':center,'condition':condition,'in_primary_162':center!='C',
                  'cohort_role':'primary_overlap' if center!='C' else 'additional_sensitivity',
                  'full_mae_hu':10.+i,'bone_mae_hu':30.+2*i}
                row.update({name:float(i+1) for name in PROTOCOL['feature_groups']['regional12']})
                row.update(pred_bone_fraction=.5,pred_bone_missing=0.,pred_interface_missing=0.)
                features.append(row)
        predictions=make_predictions(features,models,PROTOCOL)
        names,weights=contrast_specification(paired_contrasts,PROTOCOL)
        contrasts=make_prediction_contrasts(predictions,paired_contrasts,PROTOCOL,names)
        self.assertEqual(len(predictions),1440);self.assertEqual(len(contrasts),2736);self.assertEqual(len(weights),19)
        self.assertTrue(all(r['heldout_center']==r['center'] for r in predictions))
        self.assertTrue(all(r['delta_from_own_baseline_predicted_mae_hu']==0 for r in predictions if r['condition']=='baseline'))
        self.assertTrue(all(r['delta_predicted_mae_hu']==0 for r in contrasts if r['model']=='constant_train_median'))
        with self.assertRaisesRegex(ValueError,'Incomplete'):make_predictions(features[:-1],models,PROTOCOL)

    def test_wrong_provider_execution_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'SOFTWARE_ONLY_inventory.json';items=[]
            for i,name in enumerate(PROTOCOL['artifacts'].values(),1):
                items.append({'id':i,'name':name,'size_in_bytes':1,'digest':'sha256:'+'0'*64,'expired':False,
                  'url':f"https://api.github.com/repos/{PROTOCOL['repository']}/actions/artifacts/{i}",
                  'workflow_run':{'id':PROTOCOL['run_id'],'head_sha':PROTOCOL['source_commit']}})
            items[-1]['workflow_run']['head_sha']='0'*40
            path.write_text(json.dumps({'artifacts':items}))
            with self.assertRaisesRegex(ValueError,'run/commit'):select_inventory(path,PROTOCOL)

    def test_complete_archive_hash_and_internal_coverage_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'SOFTWARE_ONLY.zip';payload=b'SOFTWARE TEST DATA ONLY\n'
            with zipfile.ZipFile(path,'w') as archive:
                archive.writestr('fixture.txt',payload)
                archive.writestr('SHA256SUMS.txt',bytes_sha(payload)+'  fixture.txt\n')
            provider={'size_in_bytes':path.stat().st_size,'digest':'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()}
            verified=VerifiedArchive(path,provider,'SHA256SUMS.txt');self.assertEqual(verified.read('fixture.txt'),payload);verified.close()
            wrong=copy.deepcopy(provider);wrong['digest']='sha256:'+'0'*64
            with self.assertRaisesRegex(ValueError,'provider size or SHA256'):VerifiedArchive(path,wrong,'SHA256SUMS.txt')
            with zipfile.ZipFile(path,'a') as archive:archive.writestr('unlisted.txt',b'SOFTWARE EXTRA')
            provider={'size_in_bytes':path.stat().st_size,'digest':'sha256:'+hashlib.sha256(path.read_bytes()).hexdigest()}
            with self.assertRaisesRegex(ValueError,'cover exactly every'):VerifiedArchive(path,provider,'SHA256SUMS.txt')


if __name__=='__main__':unittest.main(verbosity=2)
