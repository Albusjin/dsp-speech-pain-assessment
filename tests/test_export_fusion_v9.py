"""Exercise V9 receipt checks with invented aggregate values and no private files."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import export_fusion_v9 as check


def fixture():
    # V8 validation is independent. Only model its fields used by V9 here.
    ids = ["sample-a", "sample-b"]
    parent = dict(source={}, bundle="audio", encoder=[], fold="fold", batch=32, seed=42)
    c = dict(parent, version="tame-fusion-9.0.0", epochs=8, stage="formal", seeds=list(check.SEEDS),
             source9={p.name: check.fingerprint(p) for p in (check.ROOT/"src/models").glob("fusion_v9*.py")},
             plan=check.fingerprint("docs/FUSION_V9_PLAN.md"),
             spectra=check.fingerprint("src/models/fusion_spectra.py"))
    metrics = {k: dict(full_accuracy=50, cold_accuracy=50,
                       **{key: [.5, .4, .6] for key in check.KEYS}) for k in check.NAMES}
    contrasts = {k: {key: [0, -.1, .1] for key in check.KEYS} for k in check.NAMES[1:]}
    support = [46, 3542, 1331, 20, 772, 510, 20, 1133]
    old = dict(config=parent, fold="fold", cache="cache",
               signature=check.digest([parent, "cache", "fold", ids]),
               results=dict(support=support, metrics={k: metrics["v8_"+k] for k in ("lora", "adversary")}))
    r = dict(config=c, fold="fold", cache="cache", version=c["version"], step="complete", exit_code=0,
             signature=check.digest([c, "cache", "fold", "v8_verified", ids]),
             trained=320, resumed=80, pids=46, samples=3542, completed_seeds=list(check.SEEDS),
             frame_origin="v8_verified", score_origin="v8_verified",
             blend=[{k: [1/len(a)]*len(a) for k, a in check.BLENDS.items()} for _ in range(5)],
             results=dict(metrics=metrics, contrasts=contrasts, reference="seven", bootstrap=2000,
                          support=support, interval="point,p2.5,p97.5", primary="plus_lora minus seven, cold_auc"))
    return json.loads(json.dumps(r)), old, ids


@patch.object(check, "validate8", lambda _: None)
class TestReceipt(unittest.TestCase):
    def test_tables(self):
        r, old, ids = fixture()
        check.validate(r, old, ids)
        with tempfile.TemporaryDirectory() as tmp, patch.object(check, "ROOT", Path(tmp)):
            docs = Path(tmp)/"docs"
            docs.mkdir()
            check.export(r)
            for key, count in [("metrics", 38), ("contrasts", 37), ("seeds", 20), ("weights", 68)]:
                with (docs/f"fusion_v9_{key}.csv").open(encoding="utf8") as file:
                    self.assertEqual(len(list(csv.DictReader(file))), count)

    def test_reject_inconsistent_receipts(self):
        for issue, change in [
            ("fits", lambda r: r.update(trained=319)),
            ("coverage", lambda r: r["results"]["metrics"].pop("rank_442")),
            ("paired difference", lambda r: r["results"]["contrasts"]["plus_lora"].update(cold_auc=[.1, 0, .2])),
            ("weights", lambda r: r["blend"][0]["seven"].pop()),
            ("v8 replay", lambda r: r["results"]["metrics"]["v8_lora"].update(full_accuracy=0)),
            ("order", lambda r: r.update(signature="stale")),
        ]:
            with self.subTest(issue=issue):
                r, old, ids = fixture()
                change(r)
                with self.assertRaisesRegex(ValueError, issue):
                    check.validate(r, old, ids)

