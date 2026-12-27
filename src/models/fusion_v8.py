"""TAME round 8. Private resumable cache and nested training. Public aggregate receipts only."""
import argparse
import hashlib
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

from src.models import fusion_frames as frames, fusion_v8_net as net
from src.models.fusion import binary_threshold, fold_version, membership, require, sha, write_json
from src.models.fusion_v8_net import PRIMARY, EXTRA
from src.models.fusion_v8_stats import summarize

VERSION = "tame-fusion-8.0.0"
PLAN = Path(__file__).resolve().parents[2]/"docs/FUSION_V8_PLAN.md"
BATCH = 32
EPOCHS = 3


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def contract(device, smoke):
    source = {p.name: sha(p) for p in Path(__file__).parent.glob("fusion_v8*.py")}
    return dict(version=VERSION, plan=sha(PLAN), source=source, seed=42, batch=BATCH, epochs=EPOCHS,
                stage="synthetic" if smoke else "formal", python=platform.python_version(),
                torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")


def atomic(path, **items):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **items)
    tmp.replace(path)
    path.with_suffix(".sha256").write_text(sha(path))


def ready(path):
    side = path.with_suffix(".sha256")
    return path.is_file() and side.is_file() and sha(path) == side.read_text().strip()


def encode(rows, bundle, front, dest, key, device):
    dest.mkdir(exist_ok=True, parents=True)
    sequences, hashes = [], []
    start = time.monotonic()
    with zipfile.ZipFile(bundle) as z, torch.no_grad():
        for i in range(0, len(rows), 100):
            path = dest/f"frames_{i:04}.npz"
            group = rows.iloc[i:i+100]
            ids = group.sample_id.astype(str).tolist()
            if not ready(path):
                values = []
                for r in group.itertuples():
                    x = net.waveform(frames.audio(z, r))
                    h = front(torch.as_tensor(x, device=device)).cpu().numpy()
                    values.append(np.column_stack([h, net.spectral(x)]).astype("f2"))
                atomic(path, ids=ids, key=key, sizes=list(map(len, values)), x=np.concatenate(values))
            with np.load(path, allow_pickle=False) as f:
                require(f["key"].item() == key and f["ids"].tolist() == ids, "frame_cache_version")
                sizes, x = f["sizes"], f["x"]
                require(len(sizes) == len(group) and (sizes > 0).all() and x.dtype == np.float16
                        and x.shape == (sizes.sum(), 784) and np.isfinite(x).all(), "frame_cache_shape")
                sequences.extend(np.split(x, np.cumsum(sizes[:-1])))
            hashes.append(path.with_suffix(".sha256").read_text().strip())
            print("L0 + DSP", len(sequences), "/", len(rows), round(time.monotonic()-start, 1), "s", flush=True)
    return sequences, digest(hashes)


class Bank:
    """Padded storage only. Attention and statistics exclude all invalid frames."""
    def __init__(self, xs, device):
        self.lengths = np.array(list(map(len, xs)))
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.values = torch.nn.utils.rnn.pad_sequence(
            [torch.as_tensor(x, dtype=dtype) for x in xs], batch_first=True).to(device)
        self.mask = torch.arange(self.values.shape[1], device=device)[None, :] < torch.as_tensor(
            self.lengths, device=device)[:, None]

    def get(self, idx):
        t = self.lengths[idx].max()
        j = torch.as_tensor(idx, device=self.device)
        a = self.values[j, :t].float()
        return a[:, :, :-net.BANDS], a[:, :, -net.BANDS:], self.mask[j, :t]


def fit(name, base, bank, train, tr, va, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net.Classifier(base, name).to(bank.device)
    optim = torch.optim.AdamW([
        {"params": [p for k, p in model.named_parameters() if not k.startswith("encoder.")], "lr": .0005},
        {"params": [p for p in model.encoder.parameters() if p.requires_grad],
         "lr": .00001 if name == "partial" else .0002}], weight_decay=.01)
    target = net.targets(train, bank.device)
    amp = bank.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256.)
    model.train()
    for epoch in range(epochs):
        order = rng.permutation(len(tr))
        for start in range(0, len(order), BATCH):
            ids = order[start:start+BATCH]
            optim.zero_grad(set_to_none=True)
            with torch.autocast(bank.device, enabled=amp, dtype=torch.float16):
                out = model(*bank.get(tr[ids]))
            obj = net.loss(name, out, target[torch.as_tensor(ids, device=bank.device)])
            scaler.scale(obj).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            scaler.step(optim)
            scaler.update()
    model.eval()
    result = []
    with torch.no_grad(), torch.autocast(bank.device, enabled=amp, dtype=torch.float16):
        for start in range(0, len(va), BATCH):
            result.append(model(*bank.get(va[start:start+BATCH]))[:, 0])
    scores = torch.cat(result).cpu().numpy().astype(float)
    require(np.isfinite(scores).all(), "scores")
    return scores


def evaluate(rows, folds, base, bank, name, dest, sig, smoke):
    dest.mkdir(parents=True, exist_ok=True)
    results, reused = [], 0
    for i in range(5):
        role = rows.pid.map(membership(folds, i)).to_numpy()
        require(set(role) == {-1, 0, 1, 2}, "fold")
        scores = np.full(len(rows), np.nan)
        for j in (0, 1, 2, -1):
            tr = np.flatnonzero((role >= 0) & (role != j))
            va = np.flatnonzero(role == j)
            inside = rows.iloc[tr]
            require(set(inside.pid).isdisjoint(rows.pid.iloc[va]), "pid")
            path = dest/f"{name}_{i}_{j}.npz"
            seed = 42+100*i+j+1
            token = digest([sig, name, i, j, seed, tr.tolist(), va.tolist()])
            if ready(path):
                reused += 1
            else:
                tic = time.monotonic()
                pred = fit(name, base, bank, inside, tr, va, seed, 1 if smoke else EPOCHS)
                atomic(path, token=token, pred=pred)
                print(name, f"outer {i+1}/5", "refit" if j == -1 else f"inner {j+1}/3",
                      round(time.monotonic()-tic, 1), "s", flush=True)
            with np.load(path, allow_pickle=False) as f:
                require(f["token"].item() == token and f["pred"].shape == (len(va),), "resume_mismatch")
                scores[va] = f["pred"]
        require(np.isfinite(scores).all(), "incomplete")
        # j=-1 has just refitted on all outer training subjects.
        cut = binary_threshold(inside[["pid", "target"]], scores[tr], 0.)
        results.append(rows.iloc[va][["sample_id", "pid", "target", "condition"]].assign(
            model=name, fold=i, score=scores[va], threshold=cut, prediction=(scores[va] >= cut).astype(int)))
    pred = pd.concat(results, ignore_index=True)
    require(len(pred) == len(rows) and pred.sample_id.is_unique
            and set(pred.sample_id) == set(rows.sample_id), "coverage")
    return pred, reused


def synthetic():
    from src.models.synthetic import generate
    from src.models.fusion import make_folds, build_cohort, read_inputs
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        root = Path(temp)/"fixture"
        generate(root)
        raw = read_inputs(root/"manifest.csv", root/"features.parquet")
        rows, _ = build_cohort(*raw, "16k_full", "ge4")
        lo = rows.condition.eq("cold") & rows.pain_score_revised.eq(4)
        rows.loc[lo, ["pain_score_revised", "target"]] = [2, 0]
        rows, folds = make_folds(rows, (root/"dev_pids.txt").read_text().split(), (0, 1), 42)
    rng = np.random.default_rng(42)
    xs = [rng.normal(size=(6+i % 5, 32+net.BANDS)).astype("f4") for i in range(len(rows))]
    return rows.reset_index(drop=True), folds, net.Block(32, 4), xs, "synthetic"


def run(args, report):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    if args.device == "cuda":
        require(torch.cuda.is_available(), "gpu")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    config = contract(args.device, args.smoke)
    start = time.monotonic()
    report.update(config=config, step="inputs")
    if args.smoke:
        rows, folds, base, xs, cache = synthetic()
    else:
        require(args.device == "cuda" and args.bundle and args.weights, "formal_needs_gpu_and_inputs")
        rows, folds = frames.cohort(args.bundle, args.work/"private")
        state = net.weights(args.weights)
        base = net.Block.pretrained(state)
        front = net.Front(state).to(args.device)
        del state
        config.update(bundle=frames.BUNDLE, encoder=frames.MODELS["m5"], fold=fold_version(folds))
        report["step"] = "frames"
        xs, cache = encode(rows, args.bundle, front, args.output/"frames", digest(config), args.device)
        del front
    key = digest([config, cache, fold_version(folds), rows.sample_id.astype(str).tolist()])
    bank = Bank(xs, args.device)
    del xs
    report.update(pids=rows.pid.nunique(), samples=len(rows), fold=fold_version(folds), cache=cache,
                  signature=key, models=[], resumed={}, step="train")
    parts = []
    names = PRIMARY if args.primary else PRIMARY+EXTRA
    for name in names:
        report["step"] = name
        part, count = evaluate(rows, folds, base, bank, name, args.output/"scores", key, args.smoke)
        parts.append(part)
        report["models"].append(name)
        report["resumed"][name] = count
        if name in (PRIMARY[-1], names[-1]):
            stage = "primary" if name == PRIMARY[-1] else "complete"
            data = pd.concat(parts, ignore_index=True)
            report["step"] = "summary"
            stats = summarize(data, args.smoke)
            data.to_csv(args.output/("private_"+stage+".csv"), index=False)
            receipt = dict(report, results=stats, step=stage, exit_code=0, seconds=time.monotonic()-start)
            write_json(args.output/("receipt_"+stage+".json"), receipt)
            print(stage, "cold within-person AUC delta", stats["contrasts"]["lora_dsp"]["cold_auc"], flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--work", type=Path, default=Path("outputs/v8-work"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--primary", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    report = dict(version=VERSION, exit_code=1, step="start")
    try:
        report = run(args, report)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(args.output/"last_run.json", report)


if __name__ == "__main__":
    main()
