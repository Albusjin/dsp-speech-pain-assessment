import unittest

import numpy as np
import pandas as pd

from src.models.fusion import pid_ridge, standardized
from src.models.fusion_v3 import contour, decisions, fold, formants, within_speaker, SPECS, EMOTION


class FusionV3Tests(unittest.TestCase):
    def test_relative_features(self):
        rows = pd.DataFrame({"f1_median": [400., 500., 0.],
                             "f2_median": [1200., 1500., 1400.],
                             "f3_median": [2400., 3000., 2800.]})
        a = formants(rows)
        np.testing.assert_allclose(a[0], a[1])
        self.assertTrue(np.isnan(a[2, :2]).all())
        self.assertAlmostEqual(a[2, 2], 1.)
        rng = np.random.default_rng(8)
        x = rng.normal(size=16000) * np.linspace(.05, 1., 16000)
        self.assertGreater(contour(x)[0], 5.)
        self.assertLess(contour(x[::-1])[0], -5.)
        np.testing.assert_allclose(contour(x), contour(.03*x+.04), atol=1e-10)
        with self.assertRaises(ValueError):
            contour(np.zeros_like(x))

    def test_dual_matches_pid_ridge(self):
        rng = np.random.default_rng(9)
        specs = SPECS | EMOTION
        keys = sorted(set().union(*specs.values()))
        blocks = {k: rng.normal(size=(48, 9)) for k in keys}
        blocks["dsp"][::3, 4] = np.nan
        pid = np.repeat(np.arange(6), [4, 8, 12, 9, 5, 10])
        y = rng.integers(2, size=48)
        train = pid < 5
        scores = decisions(blocks, specs, y, pid, train, ~train)
        for name, spec in specs.items():
            parts = []
            for key, lam in spec.items():
                a, b = standardized(blocks[key], train, ~train)
                parts.append(np.vstack([a, b])*lam/np.sqrt(a.shape[1]))
            x = np.column_stack(parts)
            coef, intercept = pid_ridge(x[train], y[train], pid[train], 1.)
            np.testing.assert_allclose(scores[name], x[~train]@coef+intercept, atol=1e-10)

    def test_paired_fit(self):
        from src.models.fusion_paired import paired_fit
        from src.models.fusion_opt import weights
        rng = np.random.default_rng(7)
        pid = np.repeat(np.arange(4), [3, 4, 5, 6])
        x, z = rng.normal(size=(18, 6)), rng.normal(size=(8, 6))
        y = rng.integers(2, size=18)
        # Explicit all-pairs formula, including unequal utterance counts.
        w = weights(pid, True)
        mat = np.eye(6)
        rhs = np.zeros(6)
        for i in range(len(x)):
            for j in range(i):
                if pid[i] == pid[j]:
                    factor = w[i]/np.sum(pid == pid[i])
                    v = x[i]-x[j]
                    mat += factor*np.outer(v, v)
                    rhs += factor*v*2*(y[i]-y[j])
        expected = np.average(2*y-1., weights=w) + (z-np.average(x, axis=0, weights=w))@np.linalg.solve(mat, rhs)
        np.testing.assert_allclose(paired_fit(x, y, pid, z), expected, atol=1e-10)

    def test_within_ranking(self):
        # The speaker with no negatives is excluded. Ties count half.
        ref = pd.DataFrame(dict(pid=[1, 1, 2, 2, 3], y_true=[0, 1, 0, 1, 1],
                                decision_score=[0, 1, 8, 8, 9], model="baseline"))
        alt = ref.assign(model="other", decision_score=[0, 2, 10, 9, 8])
        a, b = within_speaker(pd.concat([ref, alt]))
        self.assertEqual(a["n_pids"], 2)
        self.assertAlmostEqual(a["mean_within_auc"], .75)
        self.assertAlmostEqual(b["delta_vs_baseline"], -.25)

    def test_outer_isolation(self):
        rng = np.random.default_rng(42)
        rows = pd.DataFrame(dict(sample_id=np.arange(40), pid=np.repeat(np.arange(20), 2),
                                 variant_id="16k_full", target=np.tile([0, 1], 20)))
        roles = np.repeat([-1, 0, 1, 2], 10)
        specs = SPECS | EMOTION
        blocks = {k: rng.normal(size=(40, 5)) for k in sorted(set().union(*specs.values()))}
        base = fold(rows, roles, blocks, specs, 0)
        rows.loc[roles == -1, "target"] = 0
        other = fold(rows, roles, blocks, specs, 0)
        np.testing.assert_array_equal(base.decision_score, other.decision_score)
        np.testing.assert_array_equal(base.threshold, other.threshold)
        blocks["ssl"][roles == -1] += 100.
        shifted = fold(rows, roles, blocks, specs, 0)
        np.testing.assert_array_equal(base.threshold, shifted.threshold)
        self.assertFalse(np.allclose(base.decision_score, shifted.decision_score))
