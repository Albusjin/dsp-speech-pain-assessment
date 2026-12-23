import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models import fusion_v6 as run, fusion_v6_lines as lines
from src.models.fusion_v6_dsp import features
from scripts.export_fusion_v6 import metrics


class SixthRound(unittest.TestCase):
    def test_pain_auc_columns_and_contrasts_are_cohort_specific(self):
        data = pd.DataFrame(dict(pid=[1, 1, 2, 2]*2, y_true=[0, 1]*4,
                                 y_pred=[0, 1]*2+[1, 0]*2, model=["a"]*4+["b"]*4,
                                 decision_score=[-.1, .1]*2+[.1, -.1]*2))
        full = "condition_confounded_within_auc"
        for cohort, field, prefix, other in [("full", full, full, "within_auc"),
                                              ("cold", "within_auc", "auc", full)]:
            rows, contrasts = metrics(data, cohort, refs=("a",))
            self.assertEqual([r[field] for r in rows], [1., 0.])
            self.assertTrue(all(other not in r for r in rows))
            self.assertEqual((rows[0][prefix+"_lo"], rows[0][prefix+"_hi"]), (1., 1.))
            self.assertEqual([c["metric"] for c in contrasts], ["BA_pp", field])
            self.assertEqual(contrasts[1]["delta"], -1.)
        with self.assertRaises(ValueError):
            metrics(data, "unknown")

    def test_primary_dsp_uses_frame_normalized_features(self):
        self.assertEqual(run.CLEAN, ("clean40", "shape40", "lp_ssl"))
        x = np.random.default_rng(42).normal(size=16000)
        a, b = features(x), features(2*x)
        np.testing.assert_allclose(a["relative"], a["voice"]-a["low"])
        np.testing.assert_allclose(a["low"], b["low"], atol=1e-9)
        np.testing.assert_allclose(b["absolute"]-a["absolute"], 20*np.log10(2), atol=1e-9)

    def test_spectral_controls(self):
        t = np.arange(32000)/16000
        x = .24*np.sin(2*np.pi*147*t)+.03*np.sin(2*np.pi*750*t)
        _, prom = lines.prominence(x)
        self.assertGreater(prom[lines.HZ == 147].item(), 12.)
        y = lines.filter_signal(x, lambda f: (f >= 140) & (f < 150), 0.)
        np.testing.assert_allclose(y, .03*np.sin(2*np.pi*750*t), atol=1e-10)
        a, b = features(x), features(.5*x+.15)
        self.assertTrue(np.isnan(a["silence"]).all())
        for k in run.MULTI:
            np.testing.assert_allclose(a[k], b[k], atol=1e-5)
        with self.assertRaises(ValueError):
            features(np.zeros(2000))

    def test_rank_matches_explicit_pairs(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=(9, 4))
        b = rng.normal(size=(5, 4))
        rows = pd.DataFrame(dict(pid=[0]*5+[1]*4, condition=["cold"]*8+["warm"],
                                 target=[1, 1, 0, 0, 0, 0, 1, 1, 1]))
        pairs = [np.stack([a[i]-a[j] for i in pos for j in neg])
                 for pos, neg in [([0, 1], [2, 3, 4]), ([6, 7], [5])]]
        coef = np.linalg.solve(np.eye(4)+sum(p.T@p/len(p) for p in pairs),
                               sum(p.mean(0) for p in pairs))
        np.testing.assert_allclose(run.rank_fit(a, b, rows), (b-a.mean(0))@coef)

    def test_outer_isolation(self):
        rng = np.random.default_rng(42)
        rows = pd.DataFrame(dict(pid=np.repeat(np.arange(12), 4), sample_id=np.arange(48),
                                 condition=["cold", "cold", "warm", "warm"]*12,
                                 target=[0, 1, 0, 0]*12, pain_score_revised=[3, 7, 2, 1]*12))
        role = np.repeat([-1, 0, 1, 2], 12)
        blocks = {k: rng.normal(size=(48, 256 if k == "quiet" else 8))
                  for k in (*run.SINGLE, "dsp")}
        blocks["silence"][:] = np.nan
        with threadpool_limits(1):
            pred, config = run.fold(rows, blocks, role, 0)
            rows.loc[role < 0, ["target", "condition", "pain_score_revised"]] = [1, "warm", 10]
            other, cfg = run.fold(rows, blocks, role, 0)
            self.assertEqual(config, cfg)
            for k in ("threshold", "decision_score", "y_pred"):
                np.testing.assert_allclose(pred[k], other[k])
            for x in blocks.values():
                x[0] += 100
            moved, cfg2 = run.fold(rows, blocks, role, 0)
            self.assertEqual(config, cfg2)
            np.testing.assert_allclose(pred.threshold, moved.threshold)
            keep = pred.sample_id.ne(0)
            np.testing.assert_allclose(pred.decision_score[keep], moved.decision_score[keep], atol=1e-8)
        self.assertLessEqual(config["choices"]["old_cap"]["quiet"], .1500001)
        self.assertAlmostEqual(sum(config["choices"]["clean_stack"].values()), 1.)
