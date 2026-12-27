"""No recordings required for these post hoc controls."""
import unittest

import numpy as np
import pandas as pd

from scripts.dsp_condition_check import crossfit, reextract
from scripts.dsp_reference_a import extract


class TestConditionCheck(unittest.TestCase):
    def test_wave_alignment(self):
        x = np.random.default_rng(4).normal(size=16019).astype("f4")
        a = extract(x)
        b = reextract(x)
        np.testing.assert_allclose(b[:96], np.r_[a["quiet_low"], a["contrast_low"], a["quiet_mid"]],
                                   rtol=0, atol=2e-5)
        np.testing.assert_allclose(b[:16], b[96:112]-b[-1], atol=1e-8)

    def test_water_ignores_pain(self):
        ids = list(range(15))
        rows = pd.DataFrame(dict(pid=np.repeat(ids, 4), sample_id=range(60), target=[0,1,0,1]*15,
                                 condition=["warm","cold","warm","cold"]*15, x=[1.,3.,2.,2.5]*15))
        folds = pd.DataFrame([dict(pid=p, outer_fold=i, inner_fold=-1 if p//3 == i else p%3)
                              for i in range(5) for p in ids])
        a = crossfit(rows, folds, ["x"], "water")
        b = crossfit(rows.assign(target=1-rows.target), folds, ["x"], "water")
        np.testing.assert_array_equal(a.prediction, b.prediction)
        np.testing.assert_array_equal(a.score, b.score)
        np.testing.assert_array_equal(a.threshold, b.threshold)
