import unittest
import numpy as np
import pandas as pd

from scripts.dsp_ablation import A37, AGROUPS, GROUPS, MASKS, SEVEN, accuracy, design, predict
from unittest.mock import patch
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
            if family == "seven_add":
                self.assertIn(key, AGROUPS)
                self.assertEqual(mixtures[yes], (*SEVEN, "a_"+key))
                self.assertEqual(no, "seven")
            if family == "subset":
                self.assertEqual(set(SEVEN)-set(mixtures[no]), {MASKS[key][0]})
                self.assertIn(no, mixtures[no])
        self.assertEqual(MASKS["quiet_0_500"], ("quiet", 0, 16))
        self.assertEqual(MASKS["quiet_1500_3500"], ("quiet", 48, 112))

    def test_informative_eighth_branch_receives_weight(self):
        rows = pd.DataFrame(dict(pid=np.repeat(np.arange(10), 4), sample_id=np.arange(40),
                                 target=[0, 1, 1, 0]*10, condition=["warm", "cold"]*20))
        def role(_, i):
            return {j: -1 if j % 5 == i else j % 3 for j in range(10)}
        blocks = {k: np.zeros((len(rows), 1)) for k in SEVEN}
        blocks["a_f0"] = rows.target.to_numpy(float)[:, None]
        diag = []
        with patch("scripts.dsp_ablation.membership", role), patch.dict(MASKS, clear=True):
            data = predict(rows, None, blocks, {"seven": SEVEN, "a_f0": (*SEVEN, "a_f0")}, {}, diag)
        self.assertEqual(len(diag), 5)
        self.assertTrue(all(d["added_weight"] > .9 and d["changed"] > 0 for d in diag))
        augmented = data[data.model.eq("a_f0")]
        self.assertTrue(augmented.prediction.eq(augmented.target).all())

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
