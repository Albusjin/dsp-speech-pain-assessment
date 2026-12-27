"""Regenerate public v7 tables from audited private predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.export_fusion_v6 import draw, interval, metrics, diagnostics, within
from src.models import fusion_v7 as run
from src.models.fusion_v7 import (ROOT, PLAN, ALL, VIEWS, wav, v6, voice, audit, sha, require,
                                  fold_version, write_json, load_refs)

DOC = Path("docs")
REFS = ("raw_stack", "v5_spectral_stack", "v5_spectral_stack_avg", "v5_spectral_only",
        "clean_stack", "hp150_ssl", "hp150_stack", "raw_ssl", "raw_dsp")


def replay(data, model, ref):
    a, b = [data[data.model.eq(k)].sort_values("sample_id") for k in (model, ref)]
    require(len(a) > 0 and np.array_equal(a.sample_id, b.sample_id)
            and np.array_equal(a.y_pred, b.y_pred)
            and np.allclose(a.decision_score, b.decision_score, atol=1e-7, rtol=0), model+" mismatch")


def predictions(rows, folds, info):
    pred = [load_refs(rows, folds)]
    info.update(reference=sha(v6.ROOT/"predictions.csv"), runs={})
    for name in ALL:
        path = ROOT/(name+".csv")
        obj = json.loads(run.receipt(name).read_text())
        require(obj["exit_code"] == 0 and obj["predictions"] == sha(path)
                and obj["source"] == sha(Path(run.__file__)) and obj["plan"] == sha(PLAN)
                and obj["view"] == name and obj["fold"] == fold_version(folds), name+" receipt")
        if name != "raw":
            inputs = obj["inputs"]
            require(all(inputs["meta"][k] == v for k, v in wav.source().items()), "extractor")
            if name == VIEWS[0]:
                info["chunks"] = inputs["chunks"]
            require(inputs["chunks"] == info["chunks"], "changing inputs")
        frame = pd.read_csv(path, dtype={"sample_id": str, "pid": str})
        require(frame.model.str.startswith(name+"_").all(), "model identity")
        pred.append(frame)
        info["runs"][name] = sha(run.receipt(name))
    data = pd.concat(pred, ignore_index=True)
    audit(data, rows, folds)
    for model, ref in (("raw_ssl", "full_ssl"), ("raw_dsp", "v5_spectral_only"), ("voice_ssl", "hp80_ssl")):
        replay(data, model, ref)
    return data.merge(rows[["sample_id", "pid", "condition", "pain_score_revised", "rating_block_id", "hand"]],
                      on=["sample_id", "pid"], validate="m:1")


def pair_stats(data, cold):
    """Same low-class people across models. Cold ratings get one score per batch."""
    records, paired = [], {}
    for name, g in data.groupby("model"):
        low = g[g.y_true.eq(0)]
        q = low.groupby(["pid", "condition"]).y_pred.mean().unstack().dropna()
        cond = low[low.pid.isin(q.index)].assign(y_true=lambda t: t.condition.eq("cold"))
        u = np.array([within(t) for _, t in cond.groupby("pid", sort=True)])
        gap = 100*(q.cold-q.warm).to_numpy()
        c = cold[cold.model.eq(name)]
        blocks = c.groupby(["pid", "rating_block_id"], as_index=False).agg(
            y_true=("y_true", "first"), decision_score=("decision_score", "mean"), hand=("hand", "first"))
        au = np.array([within(t) for _, t in blocks.groupby("pid", sort=True)])
        same = pd.DataFrame([(pid, within(t)) for (pid, _), t in blocks.groupby(["pid", "hand"])
                             if t.y_true.nunique() == 2], columns=["pid", "auc"])
        hand = same.groupby("pid", sort=True).auc.mean().to_numpy()
        require(len(blocks) == 255 and len(au) == 20 and len(q) == 20 and len(same) == 33, "pairs")
        rec = dict(model=name, blocks=len(blocks), low_blocks=int(blocks.y_true.eq(0).sum()),
                   hand_groups=len(same), hand_pids=len(hand))
        paired[name] = {}
        for metric, values in (("block_auc", au), ("hand_block_auc", hand),
                               ("low_condition_auc", u), ("gap_pp", gap)):
            estimate = values.mean()
            samples = draw(len(values))@values
            lo, hi = interval(samples)
            rec.update({metric: estimate, metric+"_lo": lo, metric+"_hi": hi})
            paired[name][metric] = (estimate, samples)
        records.append(rec)
    contrasts = []
    for ref in ("raw_stack", "hp150_ssl", "hp150_stack", "v5_spectral_stack"):
        for name, values in paired.items():
            if name == ref:
                continue
            for k, (v, a) in values.items():
                w, b = paired[ref][k]
                l, h = interval(a-b)
                contrasts.append(dict(cohort="low_pairs" if k in ("low_condition_auc", "gap_pp") else "cold",
                                      metric=k, model=name, reference=ref, delta=v-w, low=l, high=h))
    return records, contrasts


def main():
    info = dict(source=sha(Path(__file__)), seed=42, bootstrap=2000, plan=sha(PLAN))
    rows, folds = wav.frames.cohort(wav.ARCHIVE, ROOT/"private")
    info["fold"] = fold_version(folds)
    data = predictions(rows, folds, info)
    cold = data[data.sample_id.isin(rows.sample_id[v6.cold_mask(rows)])]
    require(cold.groupby(["pid", "rating_block_id"])[["y_true",
            "hand", "pain_score_revised"]].nunique().eq(1).all().all(), "block labels")
    batch, comp = pair_stats(data, cold)
    tables = dict(metrics=[], contrasts=comp, diagnostics=diagnostics(data), batches=batch)
    for key, group in (("full", data), ("cold", cold)):
        refs = (*REFS, *(v+"_ssl" for v in VIEWS if v != "hp150"))
        results, contrasts = metrics(group, key, refs)
        tables["metrics"].extend(results)
        tables["contrasts"].extend(c for c in contrasts if c["reference"] in REFS
                                   or c["model"].split("_")[0] == c["reference"].split("_")[0])
    _, n = run.voice_data(rows, info)
    info.update(n=len(rows), pid=rows.pid.nunique(), models=data.model.nunique(),
                frames=n.sum(), frame_counts=n.sum(0).tolist(),
                fraction_median=np.median(n/n.sum(1, keepdims=True), axis=0).tolist(),
                absent=(n == 0).sum(0).tolist(), artifacts={})
    for k, records in tables.items():
        path = DOC/f"fusion_v7_{k}.csv"
        pd.DataFrame(records).to_csv(path, index=False, float_format="%.7f")
        info["artifacts"][k] = sha(path)
    write_json(ROOT/"audit.json", info)
    result = pd.DataFrame(tables["metrics"]).set_index(["model", "cohort"])
    print(result[["BA", "within_auc"]].unstack().round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
