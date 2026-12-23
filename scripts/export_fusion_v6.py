"""Rebuild public v6 aggregates from private predictions, never refit."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from src.models.evaluation import subject_components, score_components
from src.models.fusion import require, sha, write_json
from src.models import fusion_v6 as run, fusion_v6_follow as follow, fusion_v6_lines as lines
from src.models.fusion_v6 import ROOT, cold_mask, paired_gap, audit
from src.models.fusion_v6_dsp import ARCHIVE, read, cohort

DOC = Path("docs")
REF = ("v5_spectral_stack", "v5_spectral_stack_avg", "v5_spectral_only",
       "v5_baseline", "lp_ssl", "clean_stack", "quiet", "joint", "voice_norm")


def draw(n):
    return np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)/n


def interval(a):
    require(np.isfinite(a).all(), "invalid bootstrap")
    return np.quantile(a, [.025, .975])


def within(g):
    y = g.y_true.to_numpy() == 1
    n = y.sum()
    return (rankdata(g.decision_score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))


def metrics(data, label, refs=REF):
    # Both rank pain within person. Only the full cohort mixes water conditions.
    require(label in ("full", "cold"), "unknown cohort")
    auc_key = "condition_confounded_within_auc" if label == "full" else "within_auc"
    ci_key = auc_key if label == "full" else "auc"
    records, comparisons, samples = [], [], {}
    n = data.pid.nunique()
    boots = draw(n)
    for k, g in data.groupby("model"):
        mat = subject_components(g, (0, 1))
        ba = score_components(mat.mean(0), (0, 1))*100
        b = score_components(boots@mat, (0, 1))*100
        auc = np.array([within(t) for _, t in g.groupby("pid", sort=True) if t.y_true.nunique() == 2])
        u = draw(len(auc))@auc
        b_lo, b_hi = interval(b)
        u_lo, u_hi = interval(u)
        tn, fp, fn, tp = mat.mean(0)
        samples[k] = ((ba, b), (auc.mean(), u))
        records.append(dict(cohort=label, model=k, n_pids=n, n=len(g), n_high=int(g.y_true.sum()),
                            BA=ba, BA_lo=b_lo, BA_hi=b_hi, accuracy=100*g.y_pred.eq(g.y_true).mean(),
                            FPR=100*fp/(tn+fp), FNR=100*fn/(tp+fn),
                            within_n=len(auc), **{auc_key: auc.mean(), ci_key+"_lo": u_lo, ci_key+"_hi": u_hi}))
    for base in refs:
        for name in samples:
            if name == base:
                continue
            for j, key in enumerate(("BA_pp", auc_key)):
                p, a = samples[name][j]
                q, b = samples[base][j]
                lo, hi = interval(a-b)
                comparisons.append(dict(cohort=label, model=name, reference=base, metric=key,
                                        delta=p-q, low=lo, high=hi))
    return records, comparisons


def diagnostics(data):
    records = []
    for k, g in data.groupby("model"):
        w = 1/g.groupby("pid").pid.transform("size")
        auc = roc_auc_score(g.condition.eq("cold"), g.decision_score, sample_weight=w)
        low = g[g.y_true.eq(0)]
        p = low.groupby(["pid", "condition"]).y_pred.mean().unstack().dropna()
        paired = low[low.pid.isin(p.index)].assign(y_true=lambda t: t.condition.eq("cold"))
        au = np.array([within(t) for _, t in paired.groupby("pid")])
        diff = (p.cold-p.warm).to_numpy()*100
        lo, hi = interval(draw(len(p))@diff)
        al, ah = interval(draw(len(p))@au)
        exact = []
        for _, same in g.groupby(["pid", "pain_score_revised"]):
            if same.condition.nunique() == 2:
                exact.append(within(same.assign(y_true=same.condition.eq("cold"))))
        rec = dict(model=k, exact_pairs=len(exact), exact_condition_auc=np.mean(exact), condition_auc=auc, low_pairs=len(p), low_condition_auc=au.mean(),
                   cond_lo=al, cond_hi=ah, warm_FPR=100*p.warm.mean(), cold_FPR=100*p.cold.mean(),
                   gap=diff.mean(), gap_lo=lo, gap_hi=hi)
        for i, fold in g.groupby("outer_fold"):
            rec[f"fold_{i}"] = 100*score_components(subject_components(fold, (0, 1)).mean(0), (0, 1))
        records.append(rec)
    return records


def spectra(blocks, rows):
    records = []
    for k in ("absolute", "loud"):
        x = blocks[k]
        for low in (False, True):
            gap = paired_gap(x, rows, low)
            # Local prominence over flanks at ±3 and ±4 bins. Edges omitted.
            local = gap[:, 4:-4] - (gap[:, :-8]+gap[:, 1:-7]+gap[:, 7:-1]+gap[:, 8:])/4
            w = draw(len(gap))
            means = gap.mean(0)
            lo, hi = np.quantile(w@gap, [.025, .975], axis=0)
            d = local.mean(0)
            radius = np.quantile(np.abs(w@local-d).max(1), .95)
            for i, mean in enumerate(means):
                rec = dict(view=k, subset="low" if low else "all", n_pid=len(gap), hz=i*15.625,
                           cold_minus_warm_db=mean, lo=lo[i], hi=hi[i],
                           positive_fraction=(gap[:, i] > 0).mean())
                if 4 <= i < len(means)-4:
                    rec.update(peak_db=d[i-4], simultaneous_radius=radius,
                               peak_supported=abs(d[i-4]) > radius)
                records.append(rec)
    return records


def line_scan(rows, info):
    scan = follow.load_cache("scan", info, rows)
    entries = []
    for key in ("power", "level"):
        x = scan[key]
        gap = paired_gap(x, rows)
        av = gap.mean(0)
        radius = np.quantile(np.abs(draw(len(gap))@gap-av).max(1), .95)
        group = pd.DataFrame(x).groupby([rows.pid, rows.condition]).mean()
        entries.append(pd.DataFrame(dict(measure=key, hz=lines.HZ,
                       cold=group.xs("cold", level=1).mean(axis=0).to_numpy(),
                       warm=group.xs("warm", level=1).mean(axis=0).to_numpy(),
                       low_cold_minus_warm=av, positive_fraction=(gap > 0).mean(0),
                       simultaneous_radius=radius, supported=np.abs(av) > radius)))
    return pd.concat(entries, ignore_index=True).to_dict("records")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    rows, folds = cohort(ARCHIVE, ROOT/"private")
    report = json.loads((ROOT/"receipt.json").read_text(encoding="utf8"))
    path = ROOT/"predictions.csv"
    require(report["feature_digest"] == sha(run.CACHE) and report["fold"] == run.fold_version(folds), "frozen data")
    require(report["exit_code"] == 0 and report["predictions"] == sha(path)
            and report["source"] == sha(Path(run.__file__)) and report["plan"] == sha(run.PLAN),
            "run provenance")
    pred = pd.read_csv(path, dtype={"sample_id": str, "pid": str})
    refs = REF
    if args.follow:
        extra = json.loads((follow.DEST/"receipt.json").read_text(encoding="utf8"))
        more = follow.DEST/"predictions.csv"
        require(extra["exit_code"] == 0 and extra["source"] == sha(Path(follow.__file__))
                and extra["predictions"] == sha(more) and extra["scan"] == sha(lines.LINES/"receipt.json"),
                "follow provenance")
        pred = pd.concat([pred, pd.read_csv(more, dtype={"sample_id": str, "pid": str})], ignore_index=True)
        line_run = json.loads((lines.LINES/"receipt.json").read_text(encoding="utf8"))
        require(line_run["source"] == sha(Path(lines.__file__)) and line_run["plan"] == sha(lines.PLAN),
                "filter provenance")
        refs = (*REF, "sham", "offset")
        original = pred[pred.model.eq("v5_spectral_only")].sort_values("sample_id")
        sham = pred[pred.model.eq("sham")].sort_values("sample_id")
        require(np.array_equal(original.y_pred, sham.y_pred)
                and np.allclose(original.decision_score, sham.decision_score, atol=1e-6), "sham check")
    audit(pred, rows, folds)
    data = pred.merge(rows[["sample_id", "pid", "condition", "pain_score_revised"]], on=["sample_id", "pid"], validate="m:1")
    cold = data[data.sample_id.isin(rows.sample_id[cold_mask(rows)])]
    tables = {"metrics": [], "contrasts": [], "diagnostics": diagnostics(data)}
    for name, group in (("full", data), ("cold", cold)):
        m, c = metrics(group, name, refs)
        tables["metrics"].extend(m)
        tables["contrasts"].extend(c)
    results = pd.DataFrame(tables["metrics"]).set_index(["cohort", "model"])
    for k, pair in {"v5_spectral_stack": (72.383082, 57.884485),
                    "v5_spectral_stack_avg": (71.210943, 63.203571),
                    "v5_spectral_only": (72.148727, 58.371141),
                    "v5_baseline": (68.343344, 56.513700),
                    "m1_comb_37": (59.34, 53.91)}.items():
        for label, value in zip(("full", "cold"), pair):
            require(abs(results.loc[(label, k), "BA"]-value) < (.005 if k == "m1_comb_37" else 1e-6),
                    "BA reference "+k)
    blocks = read(rows)
    tables["spectrum"] = spectra(blocks, rows)
    frames, silent, voice = blocks["coverage"].T
    info = dict(seed=42, boot=2000, predictions=sha(path), exporter=sha(Path(__file__)),
                frames=frames.sum(), silent=silent.sum(), silent_n=(silent > 0).sum(),
                silent_people=rows.pid[silent > 0].nunique(), voice=voice.sum(),
                silent_cold=rows.condition[silent > 0].eq("cold").sum(),
                voice_fraction_median=np.median(voice/frames), artifacts={})
    if args.follow:
        tables["lines"] = line_scan(rows, json.loads((lines.LINES/"receipt.json").read_text(encoding="utf8")))
        info["follow"] = sha(more)
    for k, records in tables.items():
        dest = DOC/f"fusion_v6_{k}.csv"
        pd.DataFrame(records).to_csv(dest, index=False, float_format="%.7f")
        info["artifacts"][dest.name] = sha(dest)
    write_json(ROOT/"audit.json", info)
    print(results[["BA", "condition_confounded_within_auc", "within_auc"]].round(4).to_string())


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
