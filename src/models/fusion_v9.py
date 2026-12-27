"""Independent round-nine run. Past artifacts are read-only and never used as output."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.models import fusion_v8 as prev, fusion_spectra as spec, fusion_v9_models as m
from src.models.fusion import binary_threshold, fold_version, membership, require, sha, write_json
from src.models.fusion_v8 import atomic, digest, frames, net, ready
from src.models.fusion_v9_stats import paired

VERSION = "tame-fusion-9.0.0"
PLAN = Path(__file__).resolve().parents[2]/"docs/FUSION_V9_PLAN.md"
OLD = ("lora", "adversary")


def read_previous(root, rows, folds):
    r = json.loads((root/"receipt_complete.json").read_text())
    c = r["config"]
    require(r["exit_code"] == 0 and r["step"] == "complete" and r["version"] == prev.VERSION
            and c["stage"] == "formal" and c["seed"] == 42 and c["epochs"] == 3
            and c["batch"] == 32 and c["bundle"] == frames.BUNDLE
            and c["encoder"] == list(frames.MODELS["m5"]) and c["plan"] == sha(prev.PLAN)
            and c["source"] == prev.contract("cpu", False)["source"]
            and c["fold"] == r["fold"] == fold_version(folds), "v8_contract")
    require(r["signature"] == digest([c, r["cache"], r["fold"], rows.sample_id.astype(str).tolist()]),
            "v8_order")
    return r


def previous_frames(root, rows, r):
    pieces, hashes = [], []
    for i in range(0, len(rows), 100):
        path = root/"frames"/f"frames_{i:04}.npz"
        ids = rows.sample_id.iloc[i:i+100].astype(str).tolist()
        require(ready(path), "old_frame_hash")
        with np.load(path, allow_pickle=False) as f:
            require(f["key"].item() == digest(r["config"]) and f["ids"].tolist() == ids, "old_frame_ids")
            n, x = f["sizes"], f["x"]
            require(len(n) == len(ids) and (n > 0).all() and x.shape == (n.sum(), 784)
                    and x.dtype == np.float16 and np.isfinite(x).all(), "old_frame_shape")
            pieces.extend(np.split(x, np.cumsum(n[:-1])))
        hashes.append(path.with_suffix(".sha256").read_text().strip())
    require(digest(hashes) == r["cache"], "old_frame_cache")
    return pieces


def blocks_from(rows, xs, bundle, root, key):
    parts = []
    with zipfile.ZipFile(bundle) as archive:
        for i in range(0, len(rows), 100):
            batch = rows.iloc[i:i+100]
            path = root/f"dsp_{i:04}.npz"
            ids = batch.sample_id.astype(str).tolist()
            if not ready(path):
                features = [np.concatenate(spec.features(net.waveform(frames.audio(archive, r))))
                            for r in batch.itertuples()]
                atomic(path, key=key, ids=ids, features=np.asarray(features, dtype="f4"))
            with np.load(path, allow_pickle=False) as f:
                a = f["features"]
                require(f["key"].item() == key and f["ids"].tolist() == ids and a.shape == (len(ids), 2432)
                        and np.isfinite(a).all(), "dsp_cache")
                parts.append(a)
            if i % 500 == 0:
                print("DSP", i+len(batch), "/", len(rows), flush=True)
    values = np.concatenate(parts).astype(float)
    blocks = dict(zip(spec.PANELS, np.split(values, np.cumsum(spec.DIMS[:-1]), axis=1)))
    def pool(x):
        h = x[:, :768].astype("f4")
        return np.r_[h.mean(0), h.std(0)]
    blocks["ssl"] = np.stack([pool(x) for x in xs]).astype(float)
    return blocks


def splits(rows, folds):
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        require(set(role) == {-1, 0, 1, 2}, "split")
        for j in (0, 1, 2, -1):
            tr = np.flatnonzero((role >= 0) & (role != j))
            va = np.flatnonzero(role == j)
            require(set(rows.pid.iloc[tr]).isdisjoint(rows.pid.iloc[va]), "pid")
            yield i, j, tr, va


def existing_scores(root, receipt, rows, folds):
    values = {k: np.full((5, len(rows)), np.nan) for k in OLD}
    for i, j, tr, va in splits(rows, folds):
        for name in OLD:
            path = root/"scores"/f"{name}_{i}_{j}.npz"
            token = digest([receipt["signature"], name, i, j, 42+100*i+j+1, tr.tolist(), va.tolist()])
            require(ready(path), "old_score_hash")
            with np.load(path, allow_pickle=False) as f:
                require(f["token"].item() == token and f["pred"].shape == (len(va),)
                        and np.isfinite(f["pred"]).all(), "old_score_id")
                values[name][i, va] = f["pred"]
    parts = []
    for k, scores in values.items():
        for i in range(5):
            tr = rows.pid.map(membership(folds, i)).ge(0).to_numpy()
            parts.append(decision(rows, i, k, tr, scores[i]))
    stats = prev.summarize(pd.concat(parts, ignore_index=True), False)
    for k in OLD:
        for metric, item in stats["metrics"][k].items():
            require(np.allclose(item, receipt["results"]["metrics"][k][metric], atol=1e-6, rtol=0),
                    "v8_replay")
    return values


def decision(rows, i, key, tr, scores):
    cut = binary_threshold(rows.loc[tr, ["pid", "target"]], scores[tr], 0.)
    return rows.loc[~tr, ["sample_id", "pid", "condition", "target"]].assign(
        model=key, fold=i, score=scores[~tr], threshold=cut, prediction=(scores[~tr] >= cut).astype(int))


def cached(path, token, count, fn):
    resumed = ready(path)
    if not resumed:
        atomic(path, token=token, **fn())
    with np.load(path, allow_pickle=False) as f:
        require(f["token"].item() == token, "incompatible_checkpoint")
        data = {k: f[k] for k in f.files if k != "token"}
    require(data and all(a.shape == (count,) and np.isfinite(a).all() for a in data.values()), "scores")
    return data, resumed


def store(raw, result, i, va, n):
    for k, a in result.items():
        raw.setdefault(k, np.full((5, n), np.nan))[i, va] = a


def assemble(rows, folds, raw, seeds):
    require(all(np.isfinite(x).all() for x in raw.values()), "incomplete")
    weights, parts = [], []
    for i in range(5):
        tr = rows.pid.map(membership(folds, i)).ge(0).to_numpy()
        inside = rows.loc[tr]
        x = {k: v[i] for k, v in raw.items()}
        preds = {k: v for k, v in x.items() if k.startswith("matched_")}
        mix = {}

        def blend(name, keys, extra=None):
            cols = [x[k] for k in keys]
            if extra is not None:
                cols.append(extra)
            preds[name], mix[name] = m.convex(np.column_stack(cols), tr, inside)

        blend("seven", m.SEVEN)
        blend("dsp_only", spec.PANELS)
        blend("orthogonal", ["orth_"+k for k in m.SEVEN])
        for k in OLD:
            preds["v8_"+k] = x[k]
            blend("plus_"+k, m.SEVEN, np.tanh(x[k]/2))
        for name in m.VARIANTS if seeds else ():
            keys = [name+"_"+str(seed) for seed in seeds]
            preds.update({k: x[k] for k in keys})
            avg = np.mean([np.tanh(x[k]/2) for k in keys], axis=0)
            preds[name+"_avg"] = avg
            blend("plus_"+name+"_avg", m.SEVEN, avg)
        weights.append(mix)
        for key, s in preds.items():
            parts.append(decision(rows, i, key, tr, s))
    return pd.concat(parts, ignore_index=True), weights


def prepare(args, report):
    torch.manual_seed(42)
    conf = prev.contract(args.device, args.smoke)
    conf.update(version=VERSION, plan=sha(PLAN), seeds=m.SEEDS, epochs=8,
                source9={p.name: sha(p) for p in Path(__file__).parent.glob("fusion_v9*.py")},
                spectra=sha(Path(spec.__file__)))
    report["config"] = conf
    old = None
    if args.smoke:
        rows, folds, block, xs, cache = prev.synthetic()
        blocks = {k: np.random.default_rng(i).normal(size=(len(rows), 12)) for i, k in enumerate(m.SEVEN)}
        bases = (block, net.Block(32, 4))
    else:
        require(args.device == "cuda" and torch.cuda.is_available(), "gpu")
        rows, folds = frames.cohort(args.bundle, args.work/"private")
        state = net.weights(args.weights)
        bases = (net.Block.pretrained(state), m.second_layer(state))
        conf.update(bundle=frames.BUNDLE, encoder=frames.MODELS["m5"], fold=fold_version(folds))
        report["step"] = "frames"
        try:
            r = read_previous(args.previous, rows, folds)
            xs = previous_frames(args.previous, rows, r)
            cache = r["cache"]
            report["frame_origin"] = "v8_verified"
        except (ValueError, KeyError, OSError, zipfile.BadZipFile, EOFError) as e:
            print("Building isolated L0 cache", type(e).__name__, flush=True)
            xs, cache = prev.encode(rows, args.bundle, net.Front(state).to(args.device),
                                    args.output/"frames", digest(conf), args.device)
            report["frame_origin"] = "v9_rebuilt"
        del state
        if report["frame_origin"] == "v8_verified":
            try:
                old = existing_scores(args.previous, r, rows, folds)
            except (ValueError, KeyError, OSError, zipfile.BadZipFile, EOFError) as e:
                print("Rebuilding neural reference", type(e).__name__, flush=True)
        report["step"] = "dsp"
        blocks = blocks_from(rows, xs, args.bundle, args.output, digest(conf))
    report.update(score_origin="v8_verified" if old else "v9_rebuilt",
                  samples=len(rows), pids=rows.pid.nunique(), fold=fold_version(folds), cache=cache)
    sig = digest([conf, cache, report["fold"], report["score_origin"], rows.sample_id.astype(str).tolist()])
    return rows, folds, bases, prev.Bank(xs, args.device), blocks, old, sig


def run(args, report):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    start = time.monotonic()
    rows, folds, bases, bank, blocks, old, sig = prepare(args, report)
    root = args.output
    raw = {} if old is None else dict(old)
    folder = root/"scores"
    folder.mkdir(exist_ok=True)
    report.update(signature=sig, step="controls", resumed=0, trained=0)
    for i, j, tr, va in splits(rows, folds):
        seed = 42+100*i+j+1

        def fit():
            d = m.controls(blocks, rows.iloc[tr], tr, va, args.device, seed)
            if old is None:
                for k in OLD:
                    d[k] = prev.fit(k, bases[0], bank, rows.iloc[tr], tr, va, seed, 1 if args.smoke else 3)
            return d

        scores, hit = cached(folder/f"control_{i}_{j}.npz", digest([sig, i, j]), len(va), fit)
        store(raw, scores, i, va, len(rows))
        if j == -1:
            print("Controls", i+1, "/5", flush=True)

    def save(stage, seeds):
        data, beta = assemble(rows, folds, raw, seeds)
        stats = paired(data, args.smoke)
        delta = stats["contrasts"]["plus_lora"]["cold_auc"]
        print(stage, "primary delta", delta, flush=True)
        tmp = root/"private.partial"
        data.to_csv(tmp, index=False)
        tmp.replace(root/"private_latest.csv")
        receipt = dict(report, results=stats, blend=beta, completed_seeds=seeds,
                       seconds=time.monotonic()-start, exit_code=0, step=stage)
        write_json(root/("v9_"+stage+".json"), receipt)
        return receipt

    primary = save("primary", [])
    if args.primary:
        return primary
    seeds = m.SEEDS[:1] if args.smoke else m.SEEDS
    values = np.column_stack([blocks[k] for k in spec.PANELS])
    for step, seed in enumerate(seeds, 1):
        for i, j, tr, va in splits(rows, folds):
            a, b = m.standardized(values, tr, va)
            dsp = torch.zeros(values.shape, device=args.device)
            for index, arr in ((tr, a), (va, b)):
                dsp[torch.as_tensor(index, device=args.device)] = torch.as_tensor(
                    arr, dtype=torch.float32, device=args.device)
            for name in m.VARIANTS:
                task = f"{name}_{seed}"
                report["step"] = f"{task}_{i}_{j}"

                def fit_net():
                    return {task: m.train_net(name, seed+100*i+j+1, bases, bank, dsp, tr, va, rows, args.smoke)}

                results, hit = cached(folder/(report["step"]+".npz"), digest([sig, task, i, j]), len(va), fit_net)
                require(set(results) == {task}, "task")
                store(raw, results, i, va, len(rows))
                report["resumed" if hit else "trained"] += 1
            print("Seed", seed, "outer", i+1, "part", j, "done", report["trained"]+report["resumed"],
                  "/", 80*len(seeds), round(time.monotonic()-start), "s", flush=True)
        last = save("complete" if step == len(seeds) else f"seed{step}", list(seeds[:step]))
    return last


def main():
    p = argparse.ArgumentParser()
    for k in ("bundle", "weights", "previous", "work", "output"):
        p.add_argument("--"+k, type=Path, required=k == "output")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--primary", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = p.parse_args()
    if not args.smoke:
        require(args.previous and args.output.resolve().parent == args.previous.resolve().parent
                and args.output.name.startswith("fusion-v900") and not args.output.is_symlink(), "output")
    args.output.mkdir(exist_ok=True, parents=True)
    marker = args.output/"v9_config.json"
    identity = dict(version=VERSION, plan=sha(PLAN), smoke=args.smoke)
    if marker.exists():
        require(json.loads(marker.read_text()) == identity, "run_identity")
    else:
        require(not any(args.output.iterdir()), "nonempty_destination")
        write_json(marker, identity)
    report = dict(version=VERSION, step="inputs", exit_code=1)
    try:
        with threadpool_limits(2):
            report = run(args, report)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(args.output/"v9_last.json", report)


if __name__ == "__main__":
    main()
