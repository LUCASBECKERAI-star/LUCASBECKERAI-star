"""Transport/identity checks using only real case IDs and non-imaging software fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from test_primary_lock import FrozenPrimaryTests
import verify_aggregate_for_fit as gate


class AggregateGateTests(unittest.TestCase):
    def test_exact_run_then_modified_run_and_file_are_rejected(self):
        FrozenPrimaryTests.setUpClass()
        primary = FrozenPrimaryTests.path
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('verified_case_identity.csv', 'regional_features_targets.csv'):
                # Identity columns only. No generated imaging measurements and no fitting.
                FrozenPrimaryTests.cases.to_csv(root / name, index=False)
            status = {'status':'complete_exact_frozen_162','n_cases':162,'n_chunks':27,
                      'centers':{'A':54,'B':54,'C':54},'primary_manifest_sha256':gate.PRIMARY_SHA256,
                      'run_id':'SOFTWARE_TEST_RUN','commit':'SOFTWARE_TEST_COMMIT'}
            (root / 'aggregation_status.json').write_text(json.dumps(status))
            files=sorted(p for p in root.iterdir() if p.is_file())
            (root / 'SHA256SUMS.txt').write_text(''.join(gate.sha(p)+'  '+p.name+'\n' for p in files))
            result=gate.verify(root,primary,'SOFTWARE_TEST_RUN','SOFTWARE_TEST_COMMIT')
            self.assertTrue(result['verification_status'].startswith('VERIFIED'))
            for run_id, commit in [('WRONG_RUN','SOFTWARE_TEST_COMMIT'),('SOFTWARE_TEST_RUN','WRONG_COMMIT')]:
                with self.assertRaisesRegex(ValueError,'identity/status'):
                    gate.verify(root,primary,run_id,commit)
            p=root/'regional_features_targets.csv'
            p.write_text(p.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'checksum'):
                gate.verify(root,primary,'SOFTWARE_TEST_RUN','SOFTWARE_TEST_COMMIT')


if __name__ == '__main__':
    unittest.main()
