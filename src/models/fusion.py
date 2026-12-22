"""Shallow cached speech probes + DSP. No waveform or neural runtime required."""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.models.cohort import build_cohort, read_inputs
from src.models.estimators import binary_threshold, imputer
from src.models.evaluation import recompute, score
from src.models.folds import audit_folds, fold_version, make_folds, membership
from src.models.panels import PANELS
from src.models.synthetic import generate

VERSION = "tame-fusion-1.0.0"
ENC = ("m5", "m7")
CS = (0.1, 1., 10.)
SCALES = (.25, .5, 1., 2., 4.)
ALPHAS = (.25, .5, .75)
METHODS = ("ssl", "concat", "group", "late", "pid_ridge")
LAYERS = (0, 1, 2)
BASE = "m1_comb_37"
CFG = dict(version=VERSION, task="ge4", seed=42, C=CS, dsp_scale=SCALES,
           ssl_fraction=ALPHAS, layers=LAYERS, methods=METHODS, boot=2000,
           ridge_penalty=CS, primary="m5_auto_group vs m5_auto_ssl")
INPUTS = ["manifest_tame.csv", "derived/tame_v1/16k_full/features.parquet", "dev_pids.txt"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
        return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: x.item()), encoding="utf8")
    tmp.replace(path)


def cache(path, key, ids, expected, smoke):
    require(path.is_file(), "missing_" + key)
    require(sha(path) == expected, "digest_" + key)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["model_meta_json"].item())
        d = 12 if smoke else 1536
        require(meta["model"] == key and meta["dim"] == d and meta["tiny"] == smoke
                and meta["pooling"] == "hidden_states_L0_L12_mean_std"
                and meta["package"] == "analysis-b-ssl-layers-1.0.0", "encoder_meta")
        require(z["layers"].tolist() == [f"L{i}" for i in range(13)], "layer_order")
        require(z["sample_ids"].astype(str).tolist() == ids, "sample_alignment")
        x = z["features"]
        require(x.shape == (len(ids), 13, d) and x.dtype == np.float32
                and np.isfinite(x).all(), "tensor")
        return x[:, :3].copy()


def prepare(args, ref, report):
    if args.smoke:
        root = args.output / "fixture"
        if not root.exists():
            import tempfile
            staged = Path(tempfile.mkdtemp(dir=args.output)) / "fixture"
            generate(staged)
            staged.rename(root)
            staged.parent.rmdir()
        raw = read_inputs(root / "manifest.csv", root / "features.parquet")
    else:
        root = args.data
        for name, expected in zip(INPUTS, ref["inputs"]):
            require((root/name).is_file() and sha(root/name) == expected, "input_" + Path(name).stem)
        raw = read_inputs(root / INPUTS[0], root / INPUTS[1])
    dev = (root / INPUTS[2]).read_text(encoding="utf-8-sig").split()
    rows, _ = build_cohort(*raw, "16k_full", "ge4")
    if args.smoke:
        rows = rows.groupby(["pid","target"]).head(1).copy().reset_index(drop=True)
        rows.loc[rows.pid.str.split("p").str[1].astype(int).mod(2).eq(0), "condition"] = "cold"
    rows, folds = make_folds(rows, dev, (0,1), 42)
    rows = rows.reset_index(drop=True)
    audit = audit_folds(rows, folds, (0,1))
    audit.to_csv(args.output/"audit.csv", index=False)
    folds.to_csv(args.output/"folds.csv", index=False)
    overlaps = audit.filter(like="overlap").sum().to_dict()
    require(not any(overlaps.values()), "overlap")
    cold = rows.condition.eq("cold")
    cold &= rows.pid.isin(rows[cold].groupby("pid").target.nunique().loc[lambda x:x==2].index)
    report.update(samples=len(rows), pids=rows.pid.nunique(), fold_version=fold_version(folds),
                  overlaps=overlaps, cold=[rows[cold].pid.nunique(), int(cold.sum())], caches={})
    if not args.smoke:
        require((len(rows), rows.pid.nunique(), fold_version(folds)) == (3542,46,ref["fold"])
                and report["cold"] == [20,772], "frozen_cohort")
    ids = rows.sample_id.astype(str).tolist()
    xs = {}
    for i,key in enumerate(ENC):
        report["step"] = "validate_" + key
        filename = key+"_layers_L0_L12.npz"
        if args.smoke:
            path = root / filename
            rng = np.random.default_rng(42+i)
            meta = dict(model=key, dim=12, tiny=True, package="analysis-b-ssl-layers-1.0.0",
                        pooling="hidden_states_L0_L12_mean_std")
            np.savez(path, sample_ids=ids, layers=[f"L{j}" for j in range(13)],
                     model_meta_json=json.dumps(meta),
                     features=rng.normal(size=(len(ids),13,12)).astype("f4"))
            expected = sha(path)
        else:
            path = args.cache / filename
            expected = ref["cache"][key]
        xs[key] = cache(path,key,ids,expected,args.smoke)
        report["caches"][key] = expected
    return rows, folds, xs, set(rows.loc[cold,"sample_id"])


def pid_ridge(x, y, pid, penalty):
    """Equal total weight per person, unpenalized intercept, labels +/-1."""
    _, inv, count = np.unique(pid, return_inverse=True, return_counts=True)
    w = 1. / count[inv]
    w /= w.mean()
    center = np.average(x, axis=0, weights=w)
    intercept = np.average(2*y-1., weights=w)
    z = (x-center)*np.sqrt(w[:,None])
    t = (2*y-1.-intercept)*np.sqrt(w)
    dual = len(z) < z.shape[1]
    a = z@z.T if dual else z.T@z
    a.flat[::len(a)+1] += penalty
    b = solve(a, t if dual else z.T@t, assume_a="pos")
    coef = z.T@b if dual else b
    return coef, intercept-center@coef


def standardized(x, train, test):
    transform = imputer().fit(x[train])
    a,b = transform.transform(x[train]),transform.transform(x[test])
    scaler = StandardScaler().fit(a)
    return scaler.transform(a), scaler.transform(b)


def branch(a,b,y,c):
    model = LinearSVC(C=c, dual=False, random_state=42, max_iter=10000).fit(a,y)
    require(model.n_iter_ < 10000, "svm_convergence")
    raw = model.decision_function(b)
    ref = model.decision_function(a)
    return raw, (raw-ref.mean()) / max(ref.std(),1e-10)


def scores(x, dsp, y, pid, tr, va, wanted=None):
    """All fits and scale parameters use only tr. Keys: method, C/penalty, weight, DSP C."""
    a,b = standardized(dsp,tr,va)
    target = y[tr]
    if x is None:
        for c in CS:
            k = ("dsp",c,1.,0.)
            if wanted is None or k in wanted:
                yield k,branch(a,b,target,c)[0]
        return
    u,v = standardized(x,tr,va)
    dsp_scores = {}
    for c in CS:
        key = ("ssl",c,1.,0.)
        late = [k for k in (("late",c,w,dc) for dc in CS for w in ALPHAS)
                if wanted is None or k in wanted]
        if late or wanted is None or key in wanted:
            raw,s = branch(u,v,target,c)
            yield key,raw
            for dc in CS:
                subset = [k for k in late if k[3] == dc]
                if subset:
                    if dc not in dsp_scores:
                        dsp_scores[dc] = branch(a,b,target,dc)[1]
                    r = dsp_scores[dc]
                    for k in subset:
                        yield k,k[2]*s+(1-k[2])*r
    for method, scales in (("concat",(1.,)),("group",SCALES),("pid_ridge",SCALES)):
        for w in scales:
            params = [(method,c,w,0.) for c in CS]
            if wanted is not None:
                params = [k for k in params if k in wanted]
            if not params:
                continue
            us,ds = (1.,1.) if method=="concat" else (1/np.sqrt(u.shape[1]), w/np.sqrt(a.shape[1]))
            m,n = np.c_[u*us,a*ds], np.c_[v*us,b*ds]
            for k in params:
                if method == "pid_ridge":
                    coef, bias = pid_ridge(m,target,pid[tr],k[1])
                    yield k,n@coef+bias
                else:
                    yield k,branch(m,n,target,k[1])[0]

def tune(rows, role, dsp, x):
    y = rows.target.to_numpy(dtype=int)
    pid = rows.pid.to_numpy()
    train, test = role>=0, role==-1
    require(set(role)=={-1,0,1,2}, "roles")
    oof = {}
    for i in range(3):
        val = role==i
        for k,s in scores(x,dsp,y,pid,train & ~val,val):
            oof.setdefault(k,np.full(len(y),np.nan))[val] = s
    inside = rows.loc[train,["pid","target"]]
    weights = 1/inside.groupby("pid").pid.transform("size").to_numpy()
    best = {}
    for k,s in oof.items():
        require(np.isfinite(s[train]).all(), "inner_missing")
        cut = binary_threshold(inside,s[train],0.)
        correct = (s[train]>=cut)==y[train]
        ba = float(np.mean([np.average(correct[y[train]==j],weights=weights[y[train]==j]) for j in (0,1)]))
        if k[0] not in best or ba>best[k[0]]["inner_ba"]+1e-12:
            best[k[0]] = dict(params=k,threshold=cut,inner_ba=ba)
    wanted = {v["params"] for v in best.values()}
    for k,s in scores(x,dsp,y,pid,train,test,wanted):
        if k in wanted:
            best[k[0]]["decision"] = s.tolist()
    return best


def run_folds(rows, folds, xs, args, report):
    dsp = rows[list(PANELS["comb_37"])].to_numpy(dtype=float)
    roles = [rows.pid.map(membership(folds,i)).to_numpy() for i in range(5)]
    tasks = [(fold,e,l) for fold in range(5) for e,l in
             [("dsp",0)]+[(e,l) for e in ENC for l in LAYERS]]
    def worker(t):
        i,e,l = t
        dest = args.output / f"part_{i}_{e}_{l}.json"
        checkfile = dest.with_suffix(".sha256")
        if checkfile.exists() and dest.exists() and sha(dest)==checkfile.read_text():
            return json.loads(dest.read_text())
        x = None if e=="dsp" else xs[e][:,l].astype(float)
        result = tune(rows,roles[i],dsp,x)
        write_json(dest,result)
        checkfile.write_text(sha(dest))
        return result
    parts = {}
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker,t):t for t in tasks}
        for fut in as_completed(futures):
            t = futures[fut]
            parts[t] = fut.result()
            print(len(parts),"/",len(tasks),t,flush=True)
    predictions, choices = [], []
    for i,role in enumerate(roles):
        test = rows.loc[role==-1]
        def add(name,layer,info):
            s = np.asarray(info["decision"])
            choices.append(dict(model=name,fold=i,layer=layer,
                                **{k:v for k,v in info.items() if k!="decision"}))
            predictions.append(test[["sample_id","pid","variant_id"]].assign(
                task="ge4", outer_fold=i, model=name, y_true=test.target.astype(int),
                decision_score=s, y_pred=(s>=info["threshold"]).astype(int)))
        add(BASE,None,parts[i,"dsp",0]["dsp"])
        for enc in ENC:
            for method in METHODS:
                chosen = 0
                for l in LAYERS:
                    info = parts[i,enc,l][method]
                    add(f"{enc}_L{l}_{method}", l, info)
                    if info["inner_ba"]>parts[i,enc,chosen][method]["inner_ba"]+1e-12:
                        chosen = l
                add(f"{enc}_auto_{method}",chosen,parts[i,enc,chosen][method])
    write_json(args.output/"parameters.json", choices)
    report["auto_choices"] = [c for c in choices if "_auto_" in c["model"]]
    return pd.concat(predictions,ignore_index=True)


def summarize(data, dest):
    dest.mkdir(exist_ok=True)
    path = dest/"predictions.csv"
    data.to_csv(path,index=False)
    require(data.model.nunique()==41 and data.groupby("model").size().eq(data.sample_id.nunique()).all(),
            "coverage")
    metrics = recompute(path,dest)
    diff = pd.read_csv(dest/"model_differences.csv")
    require(len(diff)==820 and diff.bootstrap_valid.eq(2000).all(), "bootstrap")
    err = pd.read_csv(dest/"errors_by_true_level.csv").pivot(index="model",columns="true_level",values="recall")
    detail = []
    for name,group in data.groupby("model"):
        value = metrics.loc[metrics.model==name,"value"].item()
        require(abs(score(group,(0,1))-value)<1e-12,"recompute")
        fpr,fnr = 1-err.loc[name,0],1-err.loc[name,1]
        require(abs(1-(fpr+fnr)/2-value)<1e-10, "error_rates")
        detail.append(dict(model=name,BA=value,FPR=fpr,FNR=fnr))
    pd.DataFrame(detail).to_csv(dest/"summary.csv", index=False)
    pairs = []
    for r in diff.itertuples():
        for a,b,sign in [(r.reference_model,r.model,1),(r.model,r.reference_model,-1)]:
            if b==BASE:
                continue
            prefix = "_".join(b.split("_")[:2])
            if a==BASE or a==prefix+"_ssl" or (b.endswith("_pid_ridge") and a==b[:-9]+"group"):
                lo,hi = sorted([sign*r.ci_low,sign*r.ci_high])
                pairs.append(dict(model=b,reference=a,delta=sign*r.difference,low=lo,high=hi))
    pd.DataFrame(pairs).to_csv(dest/"contrasts.csv",index=False)
    return dict(metrics=detail,contrasts=pairs,n_pids=data.pid.nunique(),rows=data.sample_id.nunique())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--preflight",action="store_true")
    parser.add_argument("--workers",type=int,default=2,choices=range(1,9))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    start = time.monotonic()
    ref = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
    stage = "smoke" if args.smoke else ("preflight" if args.preflight else "formal")
    env = dict(python=platform.python_version(),os=platform.system(),sklearn=sklearn.__version__,
               scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__)
    config = dict(CFG,stage=stage,env=env,source={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py")) if p.stem in ("fusion","cohort","estimators","evaluation","panels","folds","splits","synthetic")},ref=ref)
    signature = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    lock = out/"config.sha256"
    require(not lock.exists() or lock.read_text()==signature,"incompatible_output")
    lock.write_text(signature)
    report = dict(config=config,package=VERSION,stage=stage,workers=args.workers,
                  config_sha256=signature,exit_code=1,step="inputs")
    try:
        rows,folds,xs,cold = prepare(args,ref,report)
        if not args.preflight:
            report["step"]="nested_fits"
            pred = run_folds(rows,folds,xs,args,report)
            report["step"]="evaluation"
            report["full"] = summarize(pred,out)
            report["cold"] = summarize(pred[pred.sample_id.isin(cold)],out/"cold")
            ba = {r["model"]:r["BA"] for r in report["full"]["metrics"]}
            if not args.smoke:
                report["step"]="anchors"
                report["anchor_deltas"] = {k:ba[k]-v for k,v in ref["anchors"].items()}
                require(abs(report["anchor_deltas"][BASE])<1e-12, "M1_anchor")
                require(max(map(abs,report["anchor_deltas"].values()))<=.005, "SSL_anchor")
        report.update(exit_code=0,step="complete")
    except Exception as exc:
        report["error_type"]=type(exc).__name__
        if isinstance(exc,ValueError):
            import traceback
            if traceback.extract_tb(exc.__traceback__)[-1].name=="require":
                report["check"]=str(exc)
        raise
    finally:
        report["seconds"] = round(time.monotonic()-start,2)
        report["artifacts"] = {p.relative_to(out).as_posix():sha(p) for p in
                               [*out.rglob("*.csv"),out/"parameters.json"] if p.is_file() and "fixture" not in p.parts}
        write_json(out/"receipt.json",report)
        print(stage,report["step"],report["seconds"],flush=True)


if __name__ == "__main__":
    main()
