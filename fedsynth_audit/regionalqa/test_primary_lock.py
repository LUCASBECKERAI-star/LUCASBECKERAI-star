"""Identity-gate checks; no invented patient images or performance measurements."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import train_regional_qa as tq


class FrozenPrimaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here = Path(__file__).resolve()
        candidates = [here.parents[1] / "protocol/primary_162_frozen.csv",
                      here.parents[2] / "protocol/primary_162_frozen.csv"]
        cls.path = next(p for p in candidates if p.exists())
        cls.cases = pd.read_csv(cls.path)[["case_id", "center"]]

    def test_exact_frozen_set_accepts_reordered_rows(self):
        receipt = tq.verify_primary_cohort(self.cases.iloc[::-1], self.path)
        self.assertEqual(receipt["n_cases"], 162)
        self.assertEqual(receipt["center_counts"], {"A": 54, "B": 54, "C": 54})

    def test_subset_or_replacement_cannot_pass_even_with_matching_features(self):
        changed = self.cases.copy()
        changed.loc[0, "case_id"] = "1BA999"
        for frame in [self.cases.iloc[:-1], changed]:
            with self.subTest(n=len(frame)), self.assertRaisesRegex(ValueError, "original frozen"):
                tq.verify_primary_cohort(frame, self.path)

    def test_modified_primary_manifest_is_not_a_new_authorized_cohort(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "primary.csv"
            p.write_bytes(self.path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                tq.verify_primary_cohort(self.cases, p)

    def test_real_fit_requires_manifest_and_fixture_entry_refuses_real_ids(self):
        with self.assertRaisesRegex(ValueError, "required"):
            tq.verify_primary_cohort(self.cases, None)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.cases.to_csv(root / "cases.csv", index=False)
            self.cases.to_csv(root / "features.csv", index=False)
            with self.assertRaisesRegex(ValueError, "refuses real patient"):
                tq.run(root / "features.csv", root / "cases.csv", root / "out", software_test_only=True)


if __name__ == "__main__":
    unittest.main()
