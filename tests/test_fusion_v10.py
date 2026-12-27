import unittest

import numpy as np
import pandas as pd

from src.models import fusion_v10 as v
from scripts.export_fusion_v10 import auc_draws, rates, st
from scripts.fusion_v10_volume import tails, difference


class TestV10(unittest.TestCase):

    def test_local_edges_ignore_center(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=16000)
        y = x.copy()
        y[1600:-1600] *= 50
        a, b = v.acoustics(x), v.acoustics(y)
        np.testing.assert_array_equal(a["local"], b["local"])
        self.assertGreater(abs(a["edge"]-b["edge"]).mean(), 10)
        np.testing.assert_allclose(v.acoustics(x*2)["quiet"], a["quiet"], atol=1e-6)
        np.testing.assert_allclose(a["quiet"], v.v7.dsp.features(v.highpass(x))[1][:16], atol=2e-5)

    def test_cold_scope(self):
        rows = pd.DataFrame(dict(pid=list("aaabbbccc"), target=[0, 1, 0, 0, 0, 1, 1, 0, 0],
                                 condition=["cold", "cold", "warm"]*3))
        np.testing.assert_array_equal(np.flatnonzero(v.cold_mask(rows)), [0, 1, 6, 7])

    def test_no_test_or_warm_labels_in_training(self):
        rows = pd.DataFrame(dict(pid=np.repeat(np.arange(8), 6), target=[0, 1, 1, 0, 0, 0]*8,
                                 condition=(["cold"]*4+["warm"]*2)*8, sample_id=np.arange(48)))
        rng = np.random.default_rng(1)
        blocks = {k: rng.normal(size=(48, 5)) for k in v.KEYS}
        role = np.repeat([-1, -1, 0, 0, 1, 1, 2, 2], 6)
        use = v.cold_mask(rows)
        altered = rows.copy()
        altered.loc[(role == -1) | ~use, "target"] ^= 1
        changed = {k: a.copy() for k, a in blocks.items()}
        for a in changed.values():
            a[(role >= 0) & ~use] *= 1000
            a[0] *= 1000
        for centered in (False, True):
            a, ma = v.train_fold(rows, role, blocks, use, 0, "check", centered)
            b, mb = v.train_fold(altered, role, changed, use, 0, "check", centered)
            self.assertEqual(ma, mb)
            self.assertEqual(ma["train_rows"], 24)
            for k in ("score", "prediction", "threshold"):
                np.testing.assert_allclose(a.loc[a.sample_id != 0, k], b.loc[b.sample_id != 0, k])

    def test_centering_and_rates(self):
        x = np.array([[1, 0], [2, 1], [5, 2], [10, 4]])
        np.testing.assert_array_equal(v.demean(x, [1, 2, 1, 2]), [[-2, -1], [-4, -1.5], [2, 1], [4, 1.5]])
        g = pd.DataFrame(dict(pid=list("aabbb"), target=[0, 1, 1, 1, 0],
                              score=[0, 1, 0, 0, 0], prediction=[0, 1, 0, 0, 0]))
        fpr, fnr = rates(g)
        np.testing.assert_allclose(st.balanced(g), 100-(fpr+fnr)/2)
        self.assertEqual(auc_draws(g)[0], .75)

    def test_volume_cut_only_uses_training_people(self):
        g = pd.DataFrame(dict(pid=np.repeat(np.arange(6), 5), fold=np.repeat(np.arange(3), 10),
                              level=list(range(5))*6, condition="cold", m1_quiet=[1, 1, 0, 0, 0]*6,
                              m1_raw=[0, 0, 0, 0, 0]*6))
        original = tails(g)
        g.loc[1:9, "level"] = -100.
        self.assertEqual(original[0].tolist(), tails(g)[0].tolist())
        for pooled in (True, False):
            result = difference(g, *original.T, "test", pooled)
            self.assertAlmostEqual(result["raw_minus_quiet"], -100.)


if __name__ == "__main__":
    unittest.main()
