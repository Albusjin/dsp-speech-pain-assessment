import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from src.models import fusion_v7 as run, fusion_v7_audio as wav, fusion_v7_voice as voice
from src.models.fusion import sha
from src.models.fusion_v7_checks import low_pairs


def synthetic():
    g = np.random.default_rng(42)
    rows = pd.DataFrame(dict(pid=np.repeat(np.arange(16), 6), sample_id=np.arange(96),
                             condition=np.tile(["cold", "warm", "cold"]*2, 16),
                             target=np.tile([0, 0, 1]*2, 16)))
    role = rows.pid.to_numpy() % 4 - 1
    blocks = {name: g.normal(size=(96, 5)) for name in ("ssl", *wav.dsp.PANELS)}
    return rows, role, blocks


class V7(unittest.TestCase):
    def test_matched_filter(self):
        t = np.arange(16000)/16000
        x = sum(np.sin(2*np.pi*f*t) for f in (49, 220, 800, 5000))
        waves, _ = wav.waveforms(x)
        self.assertEqual(waves.shape, (6, len(t)))
        self.assertTrue(np.isfinite(waves).all())
        a = np.abs(np.fft.rfft(waves))/8000
        hp, phone = a[0], a[wav.VIEWS.index("phone")]
        self.assertLess(hp[49], .01)
        self.assertGreater(hp[220], .95)
        self.assertGreater(phone[800], .98)
        self.assertLess(phone[5000], .01)

    def test_periodic_and_missing(self):
        rng = np.random.default_rng(42)
        t = np.arange(16000)/16000
        x = np.r_[np.zeros(16000), rng.normal(size=len(t)), np.sin(2*np.pi*180*t)]
        labels = wav.segment(x)
        for i in range(3):
            self.assertTrue(np.all(labels[100*i+6:100*i+94] == i))
        s, cpp, counts = voice.frame_features(np.zeros(16000))
        self.assertEqual(len(cpp), 0)
        self.assertTrue(np.isnan(s[1:]).all())
        self.assertEqual(counts[1:].sum(), 0)

    def test_no_outer_labels_or_metadata(self):
        rows, role, blocks = synthetic()
        test = role == -1
        x, a = run.fold(rows, role, 0, "raw", blocks)
        rows.loc[test, "target"] = 1-rows.loc[test, "target"]
        rows.loc[test, "condition"] = "masked"
        y, b = run.fold(rows, role, 0, "raw", blocks)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(x[["decision_score", "threshold"]], y[["decision_score", "threshold"]])
        for beta in a.values():
            self.assertAlmostEqual(sum(beta.values()), 1.)
            self.assertGreaterEqual(min(beta.values()), 0.)
        blocks["ssl"][test] += 300.
        z, c = run.fold(rows, role, 0, "raw", blocks)
        self.assertEqual(a, c)
        np.testing.assert_array_equal(z.threshold, x.threshold)
        self.assertFalse(np.allclose(z.decision_score, x.decision_score))

    def test_condition_probe_eligibility(self):
        rows, _, _ = synthetic()
        self.assertEqual(low_pairs(rows).sum(), 64)
        rows.loc[rows.pid == 0, "condition"] = "cold"
        self.assertEqual(low_pairs(rows).sum(), 60)

    def test_cache_order_and_panel_boundaries(self):
        a = np.arange(2*6*3968, dtype="f4").reshape(2, 6, -1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"test.npz"
            np.savez(path, features=a, ids=["a", "b"], counts=np.zeros((2, 3)), signature="sig")
            path.with_suffix(".sha256").write_text(sha(path))
            val, _ = wav.read(path, ["a", "b"], "sig")
            blocks = run.split(val[:, 3])
            self.assertEqual(tuple(m.shape[1] for m in blocks.values()), (1536, *wav.dsp.DIMS))
            np.testing.assert_array_equal(np.column_stack(list(blocks.values())), a[:, 3])
            for ids, sig in [(["a", "b"], "stale"), (["b", "a"], "sig")]:
                with self.assertRaises(ValueError):
                    wav.read(path, ids, sig)


if __name__ == "__main__":
    unittest.main()
