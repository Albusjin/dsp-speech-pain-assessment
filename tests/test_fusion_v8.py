import base64
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from scripts.build_fusion_v8_colab import ROOT, NAME, pack
from src.models.fusion_v8_stats import summarize
try:
    import torch
except ImportError:
    torch = None


class Notebook(unittest.TestCase):
    def test_release_payload(self):
        doc = json.loads((ROOT/"notebooks"/NAME).read_text(encoding="utf8"))
        self.assertEqual(doc["metadata"]["accelerator"], "GPU")
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                compile("".join(cell["source"]), cell["id"], "exec")
        blob = pack()
        payload = next("".join(c["source"]) for c in doc["cells"] if "payload = base64" in "".join(c["source"]))
        start = payload.index('b64decode("')+len('b64decode("')
        actual = base64.b64decode(payload[start:].split('"')[0])
        # The compression stream may differ between zlib versions.
        with zipfile.ZipFile(io.BytesIO(blob)) as a, zipfile.ZipFile(io.BytesIO(actual)) as b:
            self.assertEqual(a.namelist(), b.namelist())
            for k in a.namelist():
                self.assertIn(Path(k).suffix, (".py", ".md", ".json"))
                self.assertEqual(a.read(k), b.read(k))

    def test_paired_summary(self):
        g = pd.DataFrame(dict(sample_id=range(8), pid=[1]*4+[2]*4, fold=[0]*4+[1]*4,
                              condition=["cold","cold","warm","warm"]*2,
                              target=[0,1,0,0]*2, score=[-1.,1.,-1.,-1.]*2, threshold=0.))
        g["prediction"] = g.score.ge(0).astype(int)
        data = pd.concat([g.assign(model=k) for k in ("lora", "lora_dsp")], ignore_index=True)
        r = summarize(data, True)
        self.assertEqual(r["metrics"]["lora"]["cold_auc"], [1.]*3)
        self.assertEqual(r["contrasts"]["lora_dsp"]["cold_auc"], [0.]*3)
        data.loc[0, "target"] = 1
        with self.assertRaises(ValueError):
            summarize(data, True)


@unittest.skipIf(torch is None, "Optional PyTorch unavailable")
class Network(unittest.TestCase):
    def setUp(self):
        self.old = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def tearDown(self):
        torch.set_num_threads(self.old)

    def test_alignment_and_padding(self):
        from src.models import fusion_v8_net as n
        x = np.sin(np.arange(17031)*.13)
        self.assertEqual(n.spectral(n.waveform(x)).shape, (1+(len(x)-400)//320, 16))
        base = n.Block(32, 4)
        model = n.Classifier(base, "lora_dsp")
        a, b = torch.randn(2, 12, 32), torch.randn(2, 12, 16)
        m = torch.arange(12)[None, :] < torch.tensor([8, 12])[:, None]
        pred = model(a, b, m)
        torch.testing.assert_close(pred[0], model(a[:1, :8], b[:1, :8], m[:1, :8])[0])
        pred[:, 0].sum().backward()
        self.assertTrue(model.encoder.adapt["q"].up.weight.grad.abs().sum() > 0)
        self.assertIsNone(model.encoder.attention["q_proj"].weight.grad)
        self.assertTrue(model.guide.weight.grad.abs().sum() > 0)

    def test_resume_and_outer_isolation(self):
        from src.models import fusion_v8 as v
        rows, folds, block, xs, _ = v.synthetic()
        bank = v.Bank(xs, "cpu")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            a, count = v.evaluate(rows, folds, block, bank, "lora_dsp", path, "trial", True)
            self.assertEqual(count, 0)
            (path/"lora_dsp_1_1.npz").write_bytes(b"broken")
            b, count = v.evaluate(rows, folds, block, bank, "lora_dsp", path, "trial", True)
            self.assertEqual(count, 19)
            pd.testing.assert_frame_equal(a, b)
            with self.assertRaises(ValueError):
                v.evaluate(rows, folds, block, bank, "lora_dsp", path, "stale", True)
            te = rows.pid.map(v.membership(folds, 0)).eq(-1)
            rows.loc[te, "target"] = 1-rows.loc[te, "target"]
            rows.loc[te, "pain_score_revised"] = 5
            c, _ = v.evaluate(rows, folds, block, bank, "lora_dsp", path/"new", "new", True)
            for k in ("score", "threshold"):
                np.testing.assert_array_equal(a.loc[a.fold.eq(0), k], c.loc[c.fold.eq(0), k])


if __name__ == "__main__":
    unittest.main()
