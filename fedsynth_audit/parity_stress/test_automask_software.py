"""Small artificial-array SOFTWARE tests only; none are study results."""
import unittest
import numpy as np
from evaluate_automask import background_only_planes, evaluate_arrays


class FixedEvaluationSupport(unittest.TestCase):
    def setUp(self):
        self.ct = np.array([-800, -250, -200, 80, 200, 350, 500, 900], dtype=np.float32).reshape(2, 2, 2)
        self.fixed = np.ones_like(self.ct)
        self.planes = np.stack([self.ct.copy()] * 3)
        self.auto_mask = np.ones_like(self.ct)
        self.auto_mask[1, 1, 1] = 0

    def test_excluded_bone_remains_in_error_and_dice_evaluation(self):
        auto = background_only_planes(self.planes, self.auto_mask)
        report, control = evaluate_arrays(self.ct, self.fixed, self.planes, auto, self.auto_mask)
        rows = report['variants']
        self.assertEqual(len(rows), 3)
        self.assertEqual([r['full_n'] for r in rows], [8, 8, 8])
        self.assertEqual([r['bone_ge200_n'] for r in rows], [4, 4, 4])
        self.assertEqual(rows[0]['full_mae_hu'], 0)
        self.assertAlmostEqual(rows[1]['full_mae_hu'], (900 + 1024) / 8)
        self.assertLess(rows[1]['bone_ge200_dice_same_evaluation_roi'], 1)
        self.assertEqual(report['mask_exclusion_on_unchanged_evaluation_roi']['bone_ge200']['excluded_by_auto_mask_voxels'], 1)

    def test_fractional_nonzero_auto_mask_retains_prediction_and_inputs_unchanged(self):
        self.auto_mask[0, 0, 0] = 0.1
        before = self.planes.copy()
        changed = background_only_planes(self.planes, self.auto_mask)
        self.assertTrue(np.array_equal(before, self.planes))
        self.assertTrue(np.array_equal(changed[:, 0, 0, 0], before[:, 0, 0, 0]))
        self.assertTrue(np.all(changed[:, 1, 1, 1] == -1024))

    def test_ct_cannot_change_control_or_runtime_features(self):
        auto = background_only_planes(self.planes + 10, self.auto_mask)
        r1, c1 = evaluate_arrays(self.ct, self.fixed, self.planes, auto, self.auto_mask)
        r2, c2 = evaluate_arrays(self.ct + 300, self.fixed, self.planes, auto, self.auto_mask)
        self.assertTrue(np.array_equal(c1, c2))
        for a, b in zip(r1['variants'], r2['variants']):
            self.assertEqual({k: v for k, v in a.items() if k.startswith('qa_')},
                             {k: v for k, v in b.items() if k.startswith('qa_')})

    def test_all_three_variants_retained_even_if_auto_worse(self):
        auto = background_only_planes(self.planes + 2000, self.auto_mask)
        report, _ = evaluate_arrays(self.ct, self.fixed, self.planes, auto, self.auto_mask)
        rows = report['variants']
        self.assertEqual([r['variant'] for r in rows], ['supplied_mask_baseline', 'original_MRI_automask_inference', 'background_only_mechanistic_control'])
        self.assertGreater(rows[1]['full_mae_hu'], rows[2]['full_mae_hu'])

    def test_nonfinite_values_are_not_silently_removed(self):
        self.planes[0, 0, 0, 0] = np.nan
        self.fixed[0, 0, 0] = 0
        with self.assertRaises(ValueError):
            evaluate_arrays(self.ct, self.fixed, self.planes, self.planes, self.auto_mask)


if __name__ == '__main__':
    unittest.main()
