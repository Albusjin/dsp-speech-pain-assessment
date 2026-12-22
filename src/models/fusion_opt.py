"""Matched controls, nested fine tuning and DSP ablations from frozen probe caches."""
import argparse
import json
import hashlib
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from src.models.fusion import (prepare, require, sha, write_json, standardized, binary_threshold,
                               recompute, score, PANELS, membership, BASE, tune, ENC)

VERSION = "tame-fusion-opt-2.0.0"
W = (0., .025, .05, .1, .125, .15, .2, .25, .3, .5, 1., 2., 4.)
P = (.03, .1, .3, .5, 1., 2., 3., 10., 30.)
C = (.1, 1., 10.)
ALL = list(PANELS["comb_37"])
PER = {n for n in ALL if n.startswith("f0_")} | {"hnr_db"}
RHYTHM = {"speech_ratio", "pause_rate_hz", "speaking_rate_proxy"}
GROUPS = dict(full=ALL, core=list(PANELS["core_11"]), mfcc=list(PANELS["mfcc_26"]),
              no_period=[n for n in ALL if n not in PER],
              no_rhythm=[n for n in ALL if n not in RHYTHM])
PRIMARY = ("m5_L0_fixed_full", "m5_L0_fixed_zero")
CONFIG = dict(version=VERSION, seed=42, task="ge4", weights=W, ridge=P, svm=C,
              groups=GROUPS, primary=PRIMARY, layers=[0,1,2], boot=2000,
              matrix="L0, w=0.25 or 0, same training splits", fixed_penalty=1.,
              mask="keep full DSP divisor; remove associated missingness indicators")


def weights(pid, equal):
    if not equal:
        return np.ones(len(pid))
    _, idx, n = np.unique(pid, return_inverse=True, return_counts=True)
    w = 1./n[idx]
    return w/w.mean()


def ridge_grid(x, d, z, h, y, w, panels, penalties, scales):
    # Solve the unpenalized-intercept ridge normal equations by Schur complement.
    # Reuse the large SSL block across all masked DSP subsets and multipliers.
    xx, dd, yy = [np.average(t, axis=0, weights=w) for t in (x,d,y)]
    a,b,t = x-xx,d-dd,y-yy
    u,v = z-xx,h-dd
    aw,bw = a.T*w,b.T*w
    gram,cross,small = aw@a,aw@b,bw@b
    q,r = aw@t,bw@t
    for p in penalties:
        mat=gram.copy()
        mat.flat[::len(mat)+1]+=p
        sol=cho_solve(cho_factor(mat),np.column_stack((q,cross)))
        base=yy+u@sol[:,0]
        yield ("zero",p,0.),base
        schur=small-cross.T@sol[:,1:]
        rhs=r-cross.T@sol[:,0]
        residual=v-u@sol[:,1:]
        for name,idx in panels.items():
            k=schur[np.ix_(idx,idx)]
            sub=residual[:,idx]
            for lam in scales:
                if lam==0:
                    continue
                adjusted=k.copy()
                adjusted.flat[::len(k)+1]+=p/(lam*lam)
                yield (name,p,lam),base+sub@cho_solve(cho_factor(adjusted),rhs[idx])


def fold_scores(x, dsp, y, pid, fit, val, layer, mode):
    u,v=standardized(x,fit,val)
    a,b=standardized(dsp,fit,val)
    u,v=u/np.sqrt(u.shape[1]),v/np.sqrt(u.shape[1])
    a,b=a/np.sqrt(a.shape[1]),b/np.sqrt(a.shape[1])
    names=ALL+[ALL[i] for i in np.flatnonzero(np.isnan(dsp[fit]).any(axis=0))]
    require(len(names)==a.shape[1],"indicator alignment")
    panels={k:[i for i,n in enumerate(names) if n in cols] for k,cols in GROUPS.items()}
    w=weights(pid[fit],mode.endswith("pid"))
    if mode.startswith("ridge"):
        scales=W if mode=="ridge_pid" else (0.,.25)
        for (name,p,lam),s in ridge_grid(u,a,v,b,2*y[fit]-1.,w,
                panels if mode=="ridge_pid" and layer==0 else {"full":panels["full"]},P,scales):
            yield (name,p,lam),s
    else:
        for lam in (0.,.25):
            tr,va=(np.c_[u,lam*a],np.c_[v,lam*b]) if lam else (u,v)
            for c in C:
                clf=LinearSVC(C=c,dual=False,random_state=42,max_iter=10000)
                clf.fit(tr,y[fit],sample_weight=w)
                require(clf.n_iter_<10000,"svm convergence")
                yield ("full" if lam else "zero",c,lam),clf.decision_function(va)


def labels_for(key,mode,layer):
    panel,p,lam=key
    if layer==0 and lam in (0.,.25) and panel in ("zero","full"):
        yield mode+("_zero" if not lam else "_full")
    if mode!="ridge_pid":
        return
    if layer==0 and p==1. and lam in (0.,.25):
        yield "fixed_"+panel
    if panel=="zero":
        yield "zero"
    if panel in ("zero","full"):
        yield "fine"
        if p in (.1,1.,10.) and lam in (.25,.5,1.,2.,4.):
            yield "legacy"
    if layer==0:
        yield "adaptive"
        if lam>0:
            yield "panel_"+panel


def task(rows,role,x,dsp,layer,mode):
    y=rows.target.to_numpy(int)
    pid=rows.pid.to_numpy()
    tr,te=role>=0,role==-1
    require(set(role)=={-1,0,1,2},"inner roles")
    if mode=="baseline":
        return {"dsp":tune(rows,role,dsp,None)["dsp"]}
    idx=rows.loc[tr,["pid","target"]]
    ww=weights(pid[tr],True)
    truth=y[tr]
    sample_w=np.where(truth==0,.5/ww[truth==0].sum(),.5/ww[truth==1].sum())*ww
    oof={}
    for j in range(3):
        val=role==j
        for k,s in fold_scores(x,dsp,y,pid,tr & ~val,val,layer,mode):
            oof.setdefault(k,np.full(len(y),np.nan))[val]=s
    best={}
    for k,all_scores in oof.items():
        ss=all_scores[tr]
        require(np.isfinite(ss).all(),"inner OOF")
        cut=binary_threshold(idx,ss,0.)
        ba=float(sample_w@((ss>=cut)==truth))
        for tag in labels_for(k,mode,layer):
            if tag not in best or ba>best[tag]["inner_ba"]+1e-12:
                best[tag]=dict(params=k,threshold=cut,inner_ba=ba)
    for k,s in fold_scores(x,dsp,y,pid,tr,te,layer,mode):
        for item in best.values():
            if item["params"]==k:
                item["decision"]=s.tolist()
    return best


def run(rows,folds,xs,args,report):
    dsp=rows[ALL].to_numpy(dtype=float)
    roles=[rows.pid.map(membership(folds,i)).to_numpy() for i in range(5)]
    todo=[(i,"dsp",0,"baseline") for i in range(5)]
    for i in range(5):
        for e in ENC:
            todo.extend((i,e,l,"ridge_pid") for l in range(3))
            todo.extend((i,e,0,m) for m in ("ridge_row","svm_pid","svm_row"))
    def one(key):
        i,e,l,m=key
        f=args.output/f"part_{i}_{e}_{l}_{m}.json"
        h=f.with_suffix(".sha256")
        if f.is_file() and h.is_file() and sha(f)==h.read_text().strip():
            return json.loads(f.read_text())
        a=None if e=="dsp" else xs[e][:,l].astype(float)
        result=task(rows,roles[i],a,dsp,l,m)
        write_json(f,result)
        h.write_text(sha(f))
        return result
    parts={}
    with threadpool_limits(1),ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(one,k):k for k in todo}
        for fut in as_completed(futures):
            k=futures[fut]
            parts[k]=fut.result()
            print(len(parts),"/",len(todo),k,flush=True)
    pred,choices=[],[]
    for i,role in enumerate(roles):
        test=rows.loc[role==-1]
        def add(name,l,item):
            s=np.asarray(item["decision"])
            pred.append(test[["sample_id","pid","variant_id"]].assign(
                task="ge4",outer_fold=i,model=name,y_true=test.target.astype(int),
                decision_score=s,y_pred=(s>=item["threshold"]).astype(int)))
            choices.append(dict(model=name,fold=i,layer=l,**{k:v for k,v in item.items() if k!="decision"}))
        add(BASE,None,parts[i,"dsp",0,"baseline"]["dsp"])
        for e in ENC:
            for (j,enc,l,m),result in sorted(parts.items()):
                if i==j and enc==e:
                    for tag,item in result.items():
                        add(f"{e}_L{l}_{tag}",l,item)
            for tag in ("fine","zero","legacy"):
                candidates=[parts[i,e,l,"ridge_pid"][tag] for l in range(3)]
                l=int(np.argmax([v["inner_ba"] for v in candidates]))
                add(e+"_auto_"+tag,l,candidates[l])
    write_json(args.output/"parameters.json",choices)
    report["choices"]=choices
    return pd.concat(pred,ignore_index=True)


def summarize(data,dest):
    dest.mkdir(exist_ok=True)
    file=dest/"predictions.csv"
    data.to_csv(file,index=False)
    n=data.model.nunique()
    require(data.groupby("model").size().eq(data.sample_id.nunique()).all(),"coverage")
    metrics=recompute(file,dest)
    diffs=pd.read_csv(dest/"model_differences.csv")
    require(len(diffs)==n*(n-1)//2 and diffs.bootstrap_valid.eq(2000).all(),"bootstrap")
    errs=pd.read_csv(dest/"errors_by_true_level.csv").pivot(index="model",columns="true_level",values="recall")
    detail=[]
    for name,g in data.groupby("model"):
        ba=metrics.loc[metrics.model==name,"value"].item()
        fpr,fnr=1-errs.loc[name,0],1-errs.loc[name,1]
        require(abs(score(g,(0,1))-ba)<1e-12 and abs(ba-1+(fpr+fnr)/2)<1e-10,"BA check")
        detail.append(dict(model=name,BA=ba,FPR=fpr,FNR=fnr))
    pairs=[]
    for e in ENC:
        k=e+"_L0_"
        pairs.extend((k+"fixed_"+panel,k+"fixed_zero") for panel in GROUPS)
        pairs.extend((k+"fixed_full",k+"fixed_"+p) for p in GROUPS if p!="full")
        pairs.extend((k+"panel_"+p,k+"zero") for p in GROUPS)
        pairs.extend((e+"_auto_fine",e+"_auto_"+t) for t in ("zero","legacy"))
        pairs.extend((k+"fine",k+t) for t in ("zero","legacy"))
        pairs.extend((k+"adaptive",k+t) for t in ("zero","fine"))
        for fam in ("svm","ridge"):
            for wt in ("row","pid"):
                pre=k+fam+"_"+wt
                pairs.append((pre+"_full",pre+"_zero"))
            for inp in ("full","zero"):
                pairs.append((k+fam+"_pid_"+inp,k+fam+"_row_"+inp))
        for wt in ("row","pid"):
            for inp in ("full","zero"):
                pairs.append((k+"ridge_"+wt+"_"+inp,k+"svm_"+wt+"_"+inp))
    lookup={(r.model,r.reference_model):r for r in diffs.itertuples()}
    contrasts=[]
    for b,a in pairs:
        sign=1 if (b,a) in lookup else -1
        row=lookup[b,a] if sign==1 else lookup[a,b]
        low,high=sorted([sign*row.ci_low,sign*row.ci_high])
        contrasts.append(dict(model=b,reference=a,delta=sign*row.difference,low=low,high=high))
    pd.DataFrame(detail).sort_values("BA",ascending=False).to_csv(dest/"summary.csv",index=False)
    pd.DataFrame(contrasts).to_csv(dest/"contrasts.csv",index=False)
    return dict(n_pids=data.pid.nunique(),rows=data.sample_id.nunique(),metrics=detail,
                contrasts=contrasts,n_pairs=len(diffs))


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
    config = dict(CONFIG,stage=stage,env=env,source={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py")) if p.stem in ("fusion_opt","fusion","cohort","estimators","evaluation","panels","folds","splits","synthetic")},ref=ref)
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
            pred = run(rows,folds,xs,args,report)
            report["step"]="evaluation"
            report["full"] = summarize(pred,out)
            report["cold"] = summarize(pred[pred.sample_id.isin(cold)],out/"cold")
            ba = {r["model"]:r["BA"] for r in report["full"]["metrics"]}
            if not args.smoke:
                report["step"]="anchors"
                require(len(ba)==65,"model count")
                report["anchor_deltas"]={BASE:ba[BASE]-ref["anchors"][BASE],
                      "m5_auto_legacy":ba["m5_auto_legacy"]-.6840}
                require(abs(report["anchor_deltas"][BASE])<1e-12,"M1 anchor")
                report["check_legacy"]=bool(abs(report["anchor_deltas"]["m5_auto_legacy"])<=.005)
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
