import base64
import io
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.build_fusion_v9_colab import ROOT, NAME, FILES

try:
    import torch
except ImportError:
    torch = None


class Release(unittest.TestCase):
    def test_payload(self):
        doc = json.loads((ROOT/"notebooks"/NAME).read_text(encoding="utf8"))
        code = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
        for s in code:
            compile(s, NAME, "exec")
        blob = base64.b64decode(code[1].split('b64decode("')[1].split('"')[0])
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            self.assertEqual(z.namelist(), FILES)
            for name in FILES:
                self.assertEqual(z.read(name), (ROOT/name).read_bytes().replace(b"\r\n", b"\n"))
        self.assertNotIn("copyfile(local, saved)", code[3])


@unittest.skipIf(torch is None, "optional torch")
class RoundNine(unittest.TestCase):
    def test_pairs_and_projection(self):
        from src.models import fusion_v9_models as m
        rows = pd.DataFrame(dict(pid=np.repeat([1, 2, 3], 3), target=[0, 0, 1]*3,
                                 condition=["warm", "cold", "cold"]*3))
        a = np.array([[1., 1.], [3., 1.], [2., 5.]]*3)
        x, y = m.projection(a, a[:2], rows)
        np.testing.assert_array_equal(x[:, 0], 0)
        np.testing.assert_array_equal(y[:, 1], a[:2, 1])
        for hi, lo in m.pair_pool(rows):
            self.assertEqual(rows.pid.iloc[hi[0]], rows.pid.iloc[lo[0]])
            self.assertEqual(rows.condition.iloc[lo[0]], "cold")
            self.assertEqual(rows.target.iloc[hi[0]], 1)

    def test_checkpoint(self):
        from src.models.fusion_v9 import cached
        with TemporaryDirectory() as temp:
            path = Path(temp)/"sample.npz"
            def generate():
                return dict(x=np.ones(6))
            self.assertFalse(cached(path, "abc", 6, generate)[1])
            self.assertTrue(cached(path, "abc", 6, None)[1])
            with self.assertRaises(ValueError):
                cached(path, "def", 6, None)
            path.write_bytes(b"damaged")
            self.assertFalse(cached(path, "abc", 6, generate)[1])

    def test_outer_independent_weights(self):
        from src.models import fusion_v9_models as m
        rng = np.random.default_rng(42)
        x = rng.normal(size=(18, 8))
        tr = np.arange(18) < 12
        rows = pd.DataFrame(dict(pid=np.repeat(np.arange(6), 2), target=[0, 1]*6))
        _, first = m.convex(x, tr, rows)
        x[~tr] *= 100
        _, second = m.convex(x, tr, rows)
        np.testing.assert_array_equal(first, second)
        self.assertAlmostEqual(sum(first), 1.)
        self.assertGreaterEqual(min(first), 0.)
