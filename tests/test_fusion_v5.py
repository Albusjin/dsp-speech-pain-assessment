import unittest
from importlib.util import find_spec

import numpy as np
import pandas as pd

from src.models import fusion_bands, fusion_spectra
from src.models.fusion_v5 import blend, fold, VIEWS


class FifthRound(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(28)
        self.role = np.repeat([-1, 0, 1, 2], 10)
        self.rows = pd.DataFrame(dict(pid=np.repeat(np.arange(20), 2), sample_id=np.arange(40),
                                      variant_id="16k_full", target=np.tile([0, 1], 20)))
        keys = ("full", "lp", "dsp", "mean", "std", *fusion_bands.NAMES, *fusion_spectra.PANELS)
        self.blocks = {k: self.rng.normal(size=(40, 8)) for k in keys}
        self.blocks["dsp"][::6, 0] = np.nan

    def test_filters_and_energy(self):
        t = np.arange(16000)/16000
        x = np.sin(2*np.pi*1000*t)+np.sin(2*np.pi*4500*t)
        low, both, high = fusion_bands.filters(x)[:, 200:-200]
        self.assertLess(np.max(abs(low+high-both)), .005)
        self.assertAlmostEqual(np.std(low), 2**-.5, places=2)
        self.assertAlmostEqual(np.std(high), 2**-.5, places=2)
        raw = self.rng.normal(size=len(t))
        a = fusion_spectra.features(raw)
        b = fusion_spectra.features(.01*raw+.5)
        self.assertEqual(tuple(map(len, a)), fusion_spectra.DIMS)
        np.testing.assert_allclose(a[3], a[2]-a[1])
        for s, v in zip(a, b):
            np.testing.assert_allclose(s, v, atol=1e-8)
        with self.assertRaises(ValueError):
            fusion_spectra.features(t*0)

    def test_convex(self):
        target = 2*self.rows.target.to_numpy()-1
        x = np.column_stack([target, -target])
        _, s, w = blend(self.rows, x, np.eye(2))
        self.assertGreater(w[0], .99)
        self.assertAlmostEqual(sum(w), 1.)
        np.testing.assert_allclose(s, w)
        _, _, same = blend(self.rows, x, np.ones((6, 2))*500)
        np.testing.assert_allclose(w, same)

    def check_isolation(self, stage):
        def run(rows):
            return fold(rows, self.role, self.blocks, stage, 0, smoke=True)
        pred, weights = run(self.rows)
        altered = self.rows.copy()
        altered.loc[self.role == -1, ["target", "pid"]] = [0, 999]
        other, w2 = run(altered)
        self.assertEqual(weights, w2)
        for col in ("threshold", "decision_score", "y_pred"):
            np.testing.assert_allclose(pred[col], other[col], atol=1e-8)
        self.blocks["dsp"][self.role == -1] += 30
        shifted, w3 = run(altered)
        self.assertEqual(weights, w3)
        np.testing.assert_array_equal(pred.threshold, shifted.threshold)
        if stage == "bands":
            self.assertEqual(set(weights["band_stack"]), set(VIEWS))
            ix = pred.model == "no_dsp_stack"
            np.testing.assert_allclose(pred.decision_score[ix], shifted.decision_score[ix])
            table = pred.pivot(index="sample_id", columns="model", values="decision_score")
            np.testing.assert_allclose(table.band_stack, table[list(VIEWS)]@list(weights["band_stack"].values()))

    def test_band_isolation(self):
        self.check_isolation("bands")

    def test_spectral_isolation(self):
        self.check_isolation("spectra")

    @unittest.skipUnless(find_spec("torch"), "optional torch")
    def test_adversarial(self):
        import torch
        from src.models.fusion_adv import reverse
        x = torch.arange(8., requires_grad=True)
        rev = reverse(x, .15)
        torch.testing.assert_close(rev, x)
        rev.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, -.15))
        self.check_isolation("adv")

    def test_prompt_holdout(self):
        from src.models.fusion_stress import text_groups, masks
        rows = self.rows.assign(prompt_id=np.tile([str(i) for i in range(10)], 4))
        groups = text_groups(rows)
        coverage = np.zeros(len(rows), int)
        for held in range(3):
            tr, te = masks(rows, self.role, groups, held)
            self.assertFalse(set(rows.pid[tr]) & set(rows.pid[te]))
            self.assertFalse(set(rows.prompt_id[tr]) & set(rows.prompt_id[te]))
            coverage += te
        np.testing.assert_array_equal(coverage, self.role == -1)

    def test_noise_and_demo(self):
        from src.models.fusion_noise import noisy, SNRS
        from src.models.fusion_demo import decision
        x = self.rng.normal(size=8000)
        for snr, y in zip(SNRS, noisy(x, self.rng)):
            self.assertAlmostEqual(20*np.log10(x.std()/(y-x).std()), snr)
        params = {k: np.r_[np.zeros(n), 1.] for k, n in zip(fusion_spectra.PANELS, fusion_spectra.DIMS)}
        params.update(branches=fusion_spectra.PANELS, alpha=np.ones(6)/6, threshold=.2)
        self.assertAlmostEqual(decision(params, x), .8)
