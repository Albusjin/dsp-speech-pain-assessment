import unittest
import numpy as np
import pandas as pd

from scripts.dsp_ablation import A37, GROUPS, MASKS, SEVEN, accuracy, design
from scripts.dsp_ablation_followup import prototypes


class TestAblations(unittest.TestCase):
    def test_partitions_and_comparisons(self):
        columns = sum(GROUPS.values(), [])
        self.assertCountEqual(columns, A37)
        mixtures, svm, pairs = design()
        self.assertEqual(len(pairs), 45)
        self.assertEqual(len(set(mixtures) | set(svm)), 48)
        for family, key, yes, no in pairs:
            self.assertIn(yes, mixtures | svm)
            self.assertIn(no, mixtures | svm)
            if family == "seven":
                self.assertEqual(set(SEVEN)-set(mixtures[no]), {key})
            if family == "subset":
                self.assertEqual(set(SEVEN)-set(mixtures[no]), {MASKS[key][0]})
                self.assertIn(no, mixtures[no])
        self.assertEqual(MASKS["quiet_0_500"], ("quiet", 0, 16))
        self.assertEqual(MASKS["quiet_1500_3500"], ("quiet", 48, 112))

    def test_prototype_bins(self):
        q = np.tile(np.arange(256), (3, 1))
        out = prototypes(dict(quiet=q, active=q+1, contrast=q*0+1))
        self.assertEqual(out["quiet_low"].shape, (3, 16))
        self.assertEqual(out["quiet_mid"].shape, (3, 64))
        np.testing.assert_allclose(out["quiet_pool"][0], [1.5, 5.5, 9.5, 13.5])
        np.testing.assert_array_equal(out["active_low"]-out["quiet_low"], out["contrast_low"])

    def test_paired_accuracy(self):
        g = pd.DataFrame(dict(target=[0, 1, 1], prediction=[0, 1, 0], pid=["a", "a", "b"]))
        a = accuracy(g)
        self.assertEqual(len(a), 2001)
        self.assertAlmostEqual(a[0], 200/3)
        np.testing.assert_array_equal(accuracy(g.iloc[::-1]), a)
        np.testing.assert_array_equal(accuracy(g.assign(prediction=g.target)), 100)

