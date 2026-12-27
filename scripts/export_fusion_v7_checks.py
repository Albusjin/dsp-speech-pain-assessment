"""Public condition decoding and frozen raw classifier degradation tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.export_fusion_v6 import diagnostics, draw, interval, metrics, within
from scripts.export_fusion_v7 import DOC, replay
from src.models import fusion_v7_checks as checks
from src.models.fusion_v7 import ROOT, audit, wav, require, sha, v6, write_json


def main():
    rows, folds = wav.frames.cohort(wav.ARCHIVE, ROOT/"check_export")
    receipt = json.loads((ROOT/"checks.json").read_text())
    require(receipt["source"] == sha(Path(checks.__file__)) and receipt["checks"] == sha(checks.CHECKS)
            and receipt["stress"] == sha(checks.STRESS) and receipt["probe"] == sha(checks.PROBE)
            and receipt["raw"] == sha(ROOT/"raw.json") and receipt["exit_code"] == 0, "checks")
    dtype = {"pid": str, "sample_id": str}
    cond = pd.read_csv(checks.PROBE, dtype=dtype)
    probe = []
    for name, g in cond.groupby("model"):
        z = np.array([within(t) for _, t in g.groupby("pid", sort=True)])
        lo, hi = interval(draw(len(z))@z)
        probe.append(dict(model=name, n=len(g), n_pid=len(z), n_cold=g.y_true.sum(),
                          condition_auc=z.mean(), lo=lo, hi=hi))
    fixed = pd.read_csv(checks.STRESS, dtype=dtype)
    audit(fixed, rows, folds)
    original = pd.read_csv(ROOT/"raw.csv", dtype=dtype)
    replay(pd.concat([original, fixed]), "fixed_raw", "raw_stack")
    data = fixed.merge(rows[["pid", "sample_id", "condition", "pain_score_revised"]],
                       on=["pid", "sample_id"], validate="m:1")
    base = data[data.model.eq("fixed_raw")].set_index("sample_id").y_pred
    data["flip"] = data.y_pred.ne(data.sample_id.map(base))
    cold = data[data.sample_id.isin(rows.sample_id[v6.cold_mask(rows)])]
    tables = dict(probe=probe, stress=[], stress_delta=[], stress_diagnostics=diagnostics(data))
    for cohort, group in (("full", data), ("cold", cold)):
        m, c = metrics(group, cohort, ("fixed_raw",))
        for rec in m:
            rec["flip_pct"] = 100*group.loc[group.model.eq(rec["model"]), "flip"].mean()
        tables["stress"].extend(m)
        tables["stress_delta"].extend(c)
    info = dict(source=sha(Path(__file__)), checks=sha(ROOT/"checks.json"), artifacts={})
    for k, table in tables.items():
        path = DOC/f"fusion_v7_{k}.csv"
        pd.DataFrame(table).to_csv(path, index=False, float_format="%.7f")
        info["artifacts"][k] = sha(path)
    write_json(ROOT/"checks_audit.json", info)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
