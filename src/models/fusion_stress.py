"""Post-hoc sensitivity: hold out prompt IDs as well as speakers. Never adapt on held-out people."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.models.fusion import membership, fold_version, require, sha, write_json
from src.models.fusion_v5 import (inputs, ridge_scores, assemble, SPECS, spectra, summary)

BRANCHES = {**SPECS, **{k: {k: 1.} for k in spectra.PANELS}}
STACKS = {"spectral_stack": tuple(BRANCHES), "spectral_only": spectra.PANELS,
          "drop_quiet": tuple(k for k in BRANCHES if k != "quiet"),
          "drop_both": tuple(k for k in BRANCHES if k not in ("quiet", "contrast")),
          "minimal_dsp": ("quiet", "cepstral")}


def text_groups(rows):
    unique = np.sort(rows.prompt_id.astype(str).unique())
    require(len(unique) >= 3 and "" not in unique, "prompts")
    order = np.random.default_rng(42).permutation(unique)
    return rows.prompt_id.astype(str).map({k: i%3 for i, k in enumerate(order)}).to_numpy()


def masks(rows, role, groups, held):
    train, test = role >= 0, role == -1
    if held is not None:
        train &= groups != held
        test &= groups == held
        require(set(rows.loc[train, "prompt_id"]).isdisjoint(rows.loc[test, "prompt_id"]), "prompt leak")
    require(set(rows.loc[train, "pid"]).isdisjoint(rows.loc[test, "pid"]), "PID leak")
    require(set(role[train]) == {0, 1, 2} and test.any(), "empty split")
    return train, test


def evaluate_split(rows, role, groups, held, i, blocks):
    tr, te = masks(rows, role, groups, held)
    pid = rows.pid.to_numpy()
    y = rows.target.to_numpy(int)
    oof = {k: np.full(len(rows), np.nan) for k in BRANCHES}
    for j in range(3):
        va = tr & (role == j)
        require(set(y[va]) == {0, 1}, "inner labels")
        for k, v in ridge_scores(blocks, BRANCHES, y, pid, tr & ~va, va).items():
            oof[k][va] = v
    ext = ridge_scores(blocks, BRANCHES, y, pid, tr, te)
    used = tr | te
    pred, choice = assemble(rows.loc[used], role[used], i, {k: v[used] for k, v in oof.items()}, ext, STACKS)
    return pred.assign(prompt_fold=-1 if held is None else held), choice, int(tr.sum()), int(te.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.stage, args.smoke = "spectra", False
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    report = dict(version="tame-stress-5.1.0", stage="posthoc", seed=42, step="inputs",
                  source=sha(Path(__file__)), exit_code=1, stacks=STACKS)
    start = time.monotonic()
    try:
        rows, folds, blocks = inputs(args, report)
        groups = text_groups(rows)
        report.update(fold_version=fold_version(folds), prompts=rows.prompt_id.nunique())
        require(report["prompts"] == 189, "prompt count")
        cold = rows.condition.eq("cold")
        cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda v: v == 2].index)
        with threadpool_limits(args.threads):
            for name, held_groups in (("speaker", (None,)), ("crossed", range(3))):
                report["step"] = name
                dest = out/name
                results, checks = [], []
                for i in range(5):
                    role = rows.pid.map(membership(folds, i)).to_numpy()
                    for held in held_groups:
                        pred, choice, n, m = evaluate_split(rows, role, groups, held, i, blocks)
                        results.append(pred)
                        checks.append(dict(fold=i, held=held, train=n, test=m, weights=choice))
                        print(name, i, held, n, m, round(time.monotonic()-start, 2), flush=True)
                data = pd.concat(results, ignore_index=True)
                require(data.groupby("model").sample_id.nunique().eq(len(rows)).all()
                        and not data.duplicated(["model", "sample_id"]).any(), "coverage")
                report[name] = dict(checks=checks, full=summary(data, dest),
                    cold=summary(data[data.sample_id.isin(rows.loc[cold, "sample_id"])], dest/"cold"))
                print(name, pd.DataFrame(report[name]["full"]["metrics"]).to_string(index=False), flush=True)
        report.update(exit_code=0, step="complete")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = time.monotonic()-start
        report["artifacts"] = {f.relative_to(out).as_posix(): sha(f)
                               for name in ("speaker", "crossed") for f in (out/name).rglob("*.csv")}
        write_json(out/"receipt.json", report)


if __name__ == "__main__":
    main()
