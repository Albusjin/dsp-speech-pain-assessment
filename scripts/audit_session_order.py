"""Session-order diagnostic. Only aggregate results leave the private working directory."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.models.fusion import fold_version, require, sha, write_json
from src.models.fusion_frames import BUNDLE, cohort
from src.models.fusion_v6_dsp import ARCHIVE

SESSION = ["pid", "session_id"]


def summarize(rows, cold_only):
    fields = SESSION + ["condition", "target", "trial_order", "rating_block_id"]
    require(not rows[fields].isna().any().any() and rows.target.isin([0, 1]).all(), "invalid labels")
    require(not rows.duplicated(SESSION + ["trial_order"]).any()
            and rows.groupby(SESSION).condition.nunique().eq(1).all(), "session structure")
    data = rows[rows.condition.eq("cold")] if cold_only else rows
    keep = data.groupby(SESSION).target.transform("nunique").eq(2)
    data = data[keep].sort_values(SESSION + ["trial_order"])
    require(len(data) and data.groupby(SESSION + ["rating_block_id"]).target.nunique().eq(1).all(),
            "no dual sessions or inconsistent rating")
    records = []
    for (pid, _), g in data.groupby(SESSION):
        # Keep each contiguous block once. A repeated block after another block is invalid.
        blocks = g[g.rating_block_id.ne(g.rating_block_id.shift()).fillna(True)]
        require(blocks.rating_block_id.is_unique, "noncontiguous rating block")
        changes = np.diff(blocks.target.to_numpy(int))
        records.append(dict(pid=pid, n=len(g), blocks=len(blocks), up=(changes == 1).sum(),
                            down=(changes == -1).sum(), same=(changes == 0).sum(),
                            auc=roc_auc_score(g.target, g.trial_order)))
    tab = pd.DataFrame(records)
    return dict(cohort="cold_dual_sess" if cold_only else "all_dual_sess",
                people=tab.pid.nunique(), sessions=len(tab), sentences=len(data), blocks=tab.blocks.sum(),
                up=tab.up.sum(), down=tab.down.sum(), same=tab.same.sum(),
                bidirectional=(tab.up.gt(0) & tab.down.gt(0)).sum(),
                session_macro_auc=tab.auc.mean(), pid_macro_auc=tab.groupby("pid").auc.mean().mean())


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    rows, folds = cohort(ARCHIVE, out/"private")
    require(rows.groupby(SESSION).ngroups == 181, "frozen sessions")
    rows["trial_order"] = pd.to_numeric(rows.trial_order, errors="raise")
    table = pd.DataFrame([summarize(rows, cold) for cold in (True, False)])
    dest = out/"session_order.csv"
    table.to_csv(dest, index=False, float_format="%.9f")
    write_json(out/"receipt.json", dict(seed=42, bundle=BUNDLE, fold=fold_version(folds),
               source=sha(Path(__file__)), table=sha(dest), exit_code=0))
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/session-order-audit"))
    main(parser.parse_args().out)
