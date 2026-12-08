#!/usr/bin/env python3
"""Software guard tests only: tiny arithmetic fixtures are never study cases."""
from __future__ import annotations
import copy
import csv
import io
import hashlib
import json
import os
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

import numpy as np
from cohort import CONDITIONS,CONTRASTS,load_cohort,sha256,PRIMARY_SHA256,MODEL_SHA256
from binding import resolve_run,bind_upstream,load_bound_release
from verify_release import validate_baseline_policy,load_release
from run_case import compare_baseline
from runtime_export import export_runtime_row,REGIONAL_FEATURES,VERSION as QA_VERSION
from aggregate_stress import parse_case_rows,verify_contrasts,verify_runtime_rows,verify_baseline_comparison
from freeze_sources import source_mapping
from run_stress import metrics,paired_contrasts
from stress_conditions import condition_arrays

WORK=Path(__file__).resolve().parents[2]
POLICY=json.loads((WORK/'protocol/stress18_release_gate.json').read_text())['baseline_reproduction_policy']


def as_csv_rows(rows):
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    stream.seek(0);return list(csv.DictReader(stream))


def technical_tables():
    # Explicit nonclinical arithmetic fixture; its ID is outside all study cohorts.
    case={'case_id':'SOFTWARE_FIXTURE','center':'TEST','in_primary_162':False,'cohort_role':'software_fixture'}
    ct=np.resize(np.array([-500,-200,0,200,499,500,700,1100],dtype=np.float32),64).reshape(4,4,4)
    mask=np.ones_like(ct);mask[0,0,:]=0;mask[0,1,:]=.25
    rows=[];qa_rows=[];descriptions={}
    for i,condition in enumerate(CONDITIONS):
        pred=ct+np.float32(i+1);pred[mask==0]=-1024.
        planes={f'plane{k}':pred+np.float32(k-1) for k in range(3)}
        for plane in planes.values():plane[mask==0]=-1024.
        spread=np.ptp(np.stack(list(planes.values())),axis=0).astype(np.float32)
        endpoints=metrics(ct,pred,spread,mask)
        rows.append({**case,'condition':condition,**endpoints,'inference_seconds':1.0})
        q=export_runtime_row(case,condition,planes,mask,ct,pred,endpoints);qa_rows.append(q)
        descriptions[condition]={'runtime_qa_features_and_targets':q,'runtime_qa_extractor_version':QA_VERSION,
          'runtime_qa_extractor_sha256':sha256(WORK/'code/regionalqa/regional_qa.py')}
    return case,rows,qa_rows,descriptions


class FrozenCohortTests(unittest.TestCase):
    def test_exact18_and_disjoint_roles(self):
        cases=load_cohort(WORK/'protocol/stress_18_frozen.csv',WORK/'protocol/primary_162_frozen.csv')
        self.assertEqual(len(cases),18);self.assertEqual(sum(r['in_primary_162'] for r in cases),12)
        self.assertEqual({r['case_id'] for r in cases if not r['in_primary_162']},{'1BC001','1BC004','1BC006','1BC007','1BC008','1BC009'})

    def test_changed_role_or_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'stress.csv';path.write_text((WORK/'protocol/stress_18_frozen.csv').read_text().replace('1BC001,C,False','1BC001,C,True'))
            with self.assertRaisesRegex(ValueError,'SHA256'):
                load_cohort(path,WORK/'protocol/primary_162_frozen.csv')

    def test_blocked_gate_stops_before_upstream_fetch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'fedsynth_audit/protocol';p.mkdir(parents=True)
            (p/'stress18_release_gate.json').write_text('{"status":"BLOCKED"}')
            with self.assertRaisesRegex(ValueError,'remains blocked'):load_release(root)

    def test_same_run_binding_rejects_another_run(self):
        gate={'primary_replay_binding_mode':'same_run_successful_aggregate'}
        with patch.dict(os.environ,{'GITHUB_RUN_ID':'1234'}):
            self.assertEqual(resolve_run(gate,'1234'),1234)
            with self.assertRaisesRegex(ValueError,'actual current'):resolve_run(gate,'5678')
            with self.assertRaises(ValueError):resolve_run(gate,'')

    def test_previous_run_cannot_substitute_a_new_run(self):
        gate={'primary_replay_binding_mode':'pinned_previous_run','primary_replay_run_id':1234}
        self.assertEqual(resolve_run(gate,''),1234)
        with self.assertRaisesRegex(ValueError,'reviewed pin'):resolve_run(gate,'1235')

    def test_exact_current_ten_arms_and_nineteen_contrasts(self):
        base=np.linspace(0,1,64,dtype=np.float32).reshape(4,4,4);mask=np.ones_like(base);mask[0]=0
        original=mask.copy();names=[n for n,_,_ in condition_arrays(base,mask,'SOFTWARE_FIXTURE')]
        self.assertEqual(tuple(names),CONDITIONS);np.testing.assert_array_equal(mask,original)
        case,rows,_,_=technical_tables();self.assertEqual(tuple(r['contrast'] for r in paired_contrasts(rows)),CONTRASTS)

    def test_source_freeze_excludes_other_active_work(self):
        mapping=source_mapping(WORK,True)
        self.assertNotIn('.github/workflows/fedsynth-full162-preserved.yml',mapping)
        self.assertNotIn('fedsynth_audit/regionalqa/train_regional_qa.py',mapping)
        self.assertNotIn('fedsynth_audit/protocol/stress18_release_gate.json',mapping)
        self.assertIn('fedsynth_audit/parity_stress/run_stress.py',mapping)
        self.assertIn('fedsynth_audit/regionalqa/regional_qa.py',mapping)
        self.assertTrue(all(path.is_file() for path in mapping.values()))


class BindingIntegrationTests(unittest.TestCase):
    """Temporary software-metadata fixtures; no patient arrays or actual releases."""
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        mapping=source_mapping(WORK,True)
        for name,path in mapping.items():
            target=self.root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
        snapshot=self.root/'fedsynth_audit/stress18/source_code_sha256.json'
        snapshot.write_text(json.dumps({name:sha256(self.root/name) for name in sorted(mapping)},indent=2)+'\n')
        protocol=self.root/'fedsynth_audit/protocol';review=protocol/'software_fixture_review.txt'
        review.write_text('SOFTWARE METADATA FIXTURE ONLY. Not a real Slicer result or scientific approval.\n')
        decision={'path':review.relative_to(self.root).as_posix(),'sha256':sha256(review)}
        self.gate=json.loads((WORK/'protocol/stress18_release_gate.json').read_text())
        self.gate.update(status='APPROVED_FOR_FROZEN_STRESS18',parity_review_record=decision,reviewed_source_manifest_sha256=sha256(snapshot))
        (protocol/'stress18_release_gate.json').write_text(json.dumps(self.gate))
        (protocol/'full162_release_gate.json').write_text(json.dumps({'status':'APPROVED_FOR_FROZEN_TECHNICAL_REPLAY','parity_review_record':decision}))
        self.gate_hash=sha256(protocol/'stress18_release_gate.json')
        self.aggregate=self.root/'software_aggregate';self.aggregate.mkdir()
        with (protocol/'primary_162_frozen.csv').open(newline='') as f:primary=list(csv.DictReader(f))
        rows=[]
        for p in primary:
            row={'case_id':p['case_id'],'center':p['center'],'model_sha256':MODEL_SHA256}
            row.update({name:hashlib.sha256(('SOFTWARE_METADATA_'+p['case_id']+name).encode()).hexdigest()
                        for name in ('npz_sha256','mr_sha256','ct_sha256','mask_sha256','case_manifest_sha256')})
            rows.append(row)
        index=self.aggregate/'verified_case_identity.csv'
        with index.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        status={'status':'complete_exact_frozen_162','n_cases':162,'n_chunks':27,'primary_manifest_sha256':PRIMARY_SHA256,
          'run_id':'1234','commit':'0'*40,'worker_sha256':sha256(WORK/'code/full162/run_compact_case.py'),
          'SOFTWARE_FIXTURE_ONLY':True}
        (self.aggregate/'aggregation_status.json').write_text(json.dumps(status))
        self.env=patch.dict(os.environ,{'GITHUB_RUN_ID':'1234','GITHUB_SHA':'0'*40});self.env.start()

    def tearDown(self):self.env.stop();self.tmp.cleanup()

    def bind(self):
        result=bind_upstream(self.root,self.aggregate,self.gate,self.gate_hash,1234)
        path=self.root/'software_upstream_binding.json';path.write_text(json.dumps(result))
        return path,sha256(path)

    def test_same_run_actual_observation_roundtrip(self):
        path,digest=self.bind()
        gate,rows,gate_hash,status,index=load_bound_release(self.root,path,digest,self.aggregate)
        self.assertEqual(len(rows),18);self.assertEqual(len(index),162)
        self.assertEqual(gate['primary_aggregation_status_sha256'],sha256(self.aggregate/'aggregation_status.json'))
        self.assertEqual(gate_hash,self.gate_hash)

    def test_changed_upstream_result_bytes_rejected(self):
        path,digest=self.bind();status=self.aggregate/'aggregation_status.json';status.write_text(status.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):load_bound_release(self.root,path,digest,self.aggregate)

    def test_changed_binding_bytes_rejected(self):
        path,digest=self.bind();path.write_text(path.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'plan-job output'):load_bound_release(self.root,path,digest,self.aggregate)

    def test_incomplete_or_duplicate_primary_identity_rejected_before_binding(self):
        index=self.aggregate/'verified_case_identity.csv'
        with index.open(newline='') as f:rows=list(csv.DictReader(f))
        rows[1]['case_id']=rows[0]['case_id']
        with index.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        with self.assertRaisesRegex(ValueError,'identity index'):self.bind()


class BaselineEngineeringTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.source=Path(self.tmp.name)/'arithmetic_fixture.npz'
        self.mask=np.ones((10,10,10),dtype=np.float32);self.mask[0,0,0]=0
        self.planes={f'plane{i}':np.zeros_like(self.mask) for i in range(3)}
        for value in self.planes.values():value[self.mask==0]=-1024.
        np.savez_compressed(self.source,**self.planes)
        self.fused=self.planes['plane0'].copy()

    def tearDown(self):self.tmp.cleanup()

    def comparison(self):return compare_baseline(self.planes,self.fused,self.source,self.mask,POLICY)

    def test_exact_pass_and_all_four_quantities(self):
        result=self.comparison();self.assertTrue(result['passed']);self.assertEqual(set(result['planes']),set(POLICY['quantities']))
        verify_baseline_comparison(result,POLICY,int(np.count_nonzero(self.mask)))

    def test_small_repeat_difference_passes(self):
        for value in self.planes.values():value[self.mask!=0]=.005
        self.fused[self.mask!=0]=.005
        self.assertTrue(self.comparison()['passed'])

    def test_mean_limit_stops_even_when_max_small(self):
        self.planes['plane0'][self.mask!=0]=.02
        self.assertFalse(self.comparison()['passed'])

    def test_max_limit_stops_even_when_mean_small(self):
        self.planes['plane0'][1,1,1]=1.01
        result=self.comparison();self.assertFalse(result['passed'])
        self.assertLess(result['planes']['plane0']['fixed_nonzero_mask']['mean_abs_difference_hu'],.01)

    def test_median_is_independently_checked(self):
        self.fused[self.mask!=0]=.02
        self.assertFalse(self.comparison()['passed'])

    def test_output_background_is_exact(self):
        self.planes['plane0'][0,0,0]=0
        self.assertFalse(self.comparison()['passed'])

    def test_policy_cannot_be_relaxed_or_nan(self):
        for value in (float('nan'),float('inf'),True,2.0):
            policy=copy.deepcopy(POLICY);policy['max_abs_difference_hu']=value
            with self.assertRaises(ValueError):validate_baseline_policy(policy)

    def test_aggregate_rechecks_numeric_pass_flag(self):
        result=self.comparison();result['planes']['plane1']['fixed_nonzero_mask']['max_abs_difference_hu']=1.5
        with self.assertRaisesRegex(ValueError,'exceeds'):verify_baseline_comparison(result,POLICY,999)


class FixedTableTests(unittest.TestCase):
    def setUp(self):self.case,self.rows,self.qa,self.desc=technical_tables()

    def test_complete_table_and19_contrasts(self):
        parsed=parse_case_rows(as_csv_rows(self.rows),self.case)
        contrasts=paired_contrasts(parsed)
        for row in contrasts:row.update(in_primary_162=False,cohort_role='software_fixture')
        self.assertEqual(len(verify_contrasts(as_csv_rows(contrasts),parsed,self.case)),19)
        self.assertEqual(len(verify_runtime_rows(as_csv_rows(self.qa),parsed,self.case,self.desc)),10)

    def test_missing_arm_rejected(self):
        with self.assertRaisesRegex(ValueError,'exactly ten'):parse_case_rows(as_csv_rows(self.rows[:-1]),self.case)

    def test_changed_role_rejected(self):
        rows=as_csv_rows(self.rows);rows[2]['cohort_role']='primary_overlap'
        with self.assertRaisesRegex(ValueError,'role'):parse_case_rows(rows,self.case)

    def test_changed_roi_count_rejected(self):
        rows=as_csv_rows(self.rows);rows[2]['full_n']=str(int(rows[2]['full_n'])+1)
        with self.assertRaisesRegex(ValueError,'support'):parse_case_rows(rows,self.case)

    def test_old17_contrast_table_rejected(self):
        contrasts=paired_contrasts(self.rows)
        for row in contrasts:row.update(in_primary_162=False,cohort_role='software_fixture')
        with self.assertRaisesRegex(ValueError,'contrast set'):
            verify_contrasts(as_csv_rows(contrasts[2:]),self.rows,self.case)

    def test_qa_target_cannot_change_independently(self):
        rows=as_csv_rows(self.qa);rows[1]['bone_mae_hu']='999'
        with self.assertRaisesRegex(ValueError,'QA targets'):
            verify_runtime_rows(rows,self.rows,self.case,self.desc)

    def test_qa_feature_cannot_change_after_arm_export(self):
        rows=as_csv_rows(self.qa);rows[1]['mean_range_hu']='999'
        with self.assertRaisesRegex(ValueError,'original arm extractor'):
            verify_runtime_rows(rows,self.rows,self.case,self.desc)

    def test_qa_has_exactly_the_existing12_features(self):
        self.assertEqual(len(REGIONAL_FEATURES),12)
        self.assertEqual(set(self.qa[0])-set(self.case)-{'condition','full_mae_hu','bone_mae_hu','full_n','bone_n'},set(REGIONAL_FEATURES))

    def test_reference_ct_does_not_change_runtime_features(self):
        mask=np.ones((4,4,4),dtype=np.float32)
        planes={f'plane{i}':np.full(mask.shape,100+i,dtype=np.float32) for i in range(3)}
        fused=planes['plane1'];spread=np.ptp(np.stack(list(planes.values())),axis=0)
        first=np.full(mask.shape,500,dtype=np.float32);second=first+30
        a=export_runtime_row(self.case,'baseline',planes,mask,first,fused,metrics(first,fused,spread,mask))
        b=export_runtime_row(self.case,'baseline',planes,mask,second,fused,metrics(second,fused,spread,mask))
        self.assertEqual({k:a[k] for k in REGIONAL_FEATURES},{k:b[k] for k in REGIONAL_FEATURES})
        self.assertNotEqual(a['full_mae_hu'],b['full_mae_hu'])


if __name__=='__main__':unittest.main(verbosity=2)
