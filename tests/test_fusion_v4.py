import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

from src.models.fusion import pid_ridge, standardized
from src.models.fusion_frames import BUNDLE, MODELS
from src.models.fusion_v4 import KERNELS, cached, fold, scores, weights


class KernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.rows = pd.DataFrame(dict(sample_id=np.arange(36), pid=np.repeat(np.arange(8),
                                 [4, 5, 3, 6, 4, 5, 5, 4]), variant_id="16k_full",
                                 target=np.tile([0, 1], 18)))
        self.role = self.rows.pid.to_numpy()//2-1
        self.xs = [rng.normal(size=(36, 6)) for _ in range(2)]
        self.d = rng.normal(size=(36, 4))
        self.d[::3, 0] = np.nan

    def test_all_scores_against_direct_solutions(self):
        tr, te = self.role >= 0, self.role == -1
        pid = self.rows.pid.to_numpy()
        y = self.rows.target.to_numpy()
        actual = scores(self.xs, self.d, y, pid, tr, te)
        self.assertEqual(len(actual), 18)
        w = weights(pid[tr], True)
        n = int(tr.sum())
        def scale(x):
            u, v = standardized(x, tr, te)
            return np.vstack((u, v))/np.sqrt(u.shape[1])
        d = scale(self.d)
        for prefix, raw in zip(("", "lp_"), self.xs):
            x = scale(raw)
            xt = np.c_[x, d*.25]
            beta, bias = pid_ridge(xt[:n], y[tr], pid[tr], 1.)
            np.testing.assert_allclose(actual[prefix+"baseline"], xt[n:]@beta+bias, atol=1e-10)
            inter = np.einsum("ij,ik->ijk", x, d).reshape(len(y), -1)
            for name, (u, v, a, b, c, r) in KERNELS.items():
                explicit = np.c_[x*np.sqrt(u), d*np.sqrt(v), inter*np.sqrt(c)]
                k = explicit@explicit.T+a*rbf_kernel(x, gamma=.5)+b*rbf_kernel(d, gamma=.5)
                k[:n, :n] += r*(pid[tr, None] == pid[tr])
                system = np.block([[k[:n, :n]+np.diag(1/w), np.ones((n, 1))],
                                   [np.ones((1, n)), np.zeros((1, 1))]])
                sol = np.linalg.solve(system, np.r_[2*y[tr]-1., 0.])
                np.testing.assert_allclose(actual[prefix+name], k[n:, :n]@sol[:-1]+sol[-1], atol=1e-10)
        for k in ("baseline", "hybrid"):
            np.testing.assert_allclose(actual["late_"+k], .5*(actual[k]+actual["lp_"+k]))

    def test_outer_labels_identities_and_thresholds(self):
        base = fold(self.rows, self.role, self.xs, self.d, 0)
        rows = self.rows.copy()
        test = self.role == -1
        rows.loc[test, "target"] = 0
        rows.loc[test, "pid"] = 999
        other = fold(rows, self.role, self.xs, self.d, 0)
        np.testing.assert_array_equal(base.decision_score, other.decision_score)
        np.testing.assert_array_equal(base.threshold, other.threshold)
        d = self.d.copy()
        d[test] += 50
        shifted = fold(rows, self.role, self.xs, d, 0)
        np.testing.assert_array_equal(base.threshold, shifted.threshold)
        mask = base.model.str.endswith("_no_dsp")
        np.testing.assert_array_equal(base.decision_score[mask], shifted.decision_score[mask])
        self.assertFalse(np.allclose(base.decision_score, shifted.decision_score))

    def test_cache_rejects_corruption_and_misalignment(self):
        import src.models.fusion_frames as frames
        h = hashlib.sha256(Path(frames.__file__).read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = root/"m5_0000.npz"
            x = np.zeros((len(self.rows), 1536), dtype="f4")
            np.savez(p, ids=self.rows.sample_id.astype(str).tolist(), ssl=x, lp=x,
                     signature=json.dumps([BUNDLE, MODELS["m5"], h, "test", "test", "cpu"]))
            sidecar = p.with_suffix(".sha256")
            sidecar.write_text(hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(len(cached(self.rows, root, {})), 2)
            with self.assertRaisesRegex(ValueError, "alignment"):
                cached(self.rows.iloc[::-1], root, {})
            sidecar.write_text("invalid")
            with self.assertRaisesRegex(ValueError, "digest"):
                cached(self.rows, root, {})

    def test_ordinal_gradient_and_outer_isolation(self):
        from src.models.fusion_ordinal import objective, LOSSES, CUTS, predict
        from scipy.optimize import approx_fprime
        rng = np.random.default_rng(39)
        rating = np.where(self.rows.target == 1, rng.integers(4, 11, 36), rng.integers(1, 4, 36))
        theta = rng.normal(size=15)
        data = (self.xs[0], (rating[:, None] >= CUTS).astype(float), np.ones(len(rating)), LOSSES["joint"])
        numeric = approx_fprime(theta, lambda v: objective(v, *data)[0], 1e-7)
        np.testing.assert_allclose(numeric, objective(theta, *data)[1], atol=2e-6)
        rows = self.rows.assign(score=rating)
        base = predict(rows, self.role, self.xs, self.d, 0)
        rows.loc[self.role == -1, ["score", "target"]] = [1., 0]
        alt = predict(rows, self.role, self.xs, self.d, 0)
        np.testing.assert_allclose(base.decision_score, alt.decision_score, atol=1e-10)
        np.testing.assert_allclose(base.threshold, alt.threshold, atol=1e-10)
