"""Frozen L0 re-extraction, three additional views. Never use labels for pooling."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from src.dsp_core.preprocessing import apply_lowpass_3500hz
from src.models.fusion_frames import BUNDLE, MODELS, audio, cohort, load
from src.models.fusion import require, sha, write_json

NAMES = ("lp20", "lp55", "hp35")
VERSION = "tame-bands-5.0.0"


def filters(x):
    def lp(hz):
        return apply_lowpass_3500hz(x, 16000, hz, hz+500)
    return np.stack([lp(2000), lp(5500), x-lp(3500)])


def encode(x, model):
    import torch
    with torch.inference_mode():
        t = torch.as_tensor(filters(x), dtype=torch.float32)
        t = (t-t.mean(1, keepdim=True))/torch.sqrt(t.var(1, unbiased=False, keepdim=True)+1e-7)
        h = model(t).last_hidden_state
        return torch.cat([h.mean(1), h.std(1, unbiased=False)], dim=1).numpy()


def read_part(p, ids):
    require(sha(p) == p.with_suffix(".sha256").read_text().strip(), "band hash")
    with np.load(p, allow_pickle=False) as z:
        require(z["ids"].tolist() == ids and z["names"].tolist() == list(NAMES), "band order")
        require(z["source"].item() == sha(Path(__file__)) and z["bundle"].item() == BUNDLE,
                "band provenance")
        a = z["features"]
        require(a.dtype == np.float32 and a.shape == (len(ids), len(NAMES), 1536)
                and np.isfinite(a).all(), "band features")
        return a


def parts(rows, root):
    for i in range(0, len(rows), 100):
        batch = rows.iloc[i:i+100]
        yield batch, root/f"multi_{i:04}.npz", batch.sample_id.astype(str).tolist()


def main():
    import torch
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    p.add_argument("--weights", type=Path, default=Path("outputs/fusion-v3/weights/m5"))
    p.add_argument("--output", type=Path, default=Path("outputs/fusion-v5/bands"))
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    report = dict(version=VERSION, source=sha(Path(__file__)), bundle=BUNDLE, model=MODELS["m5"],
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  device="cpu", threads=args.threads, views=NAMES, step="inputs", exit_code=1)
    start = time.monotonic()
    try:
        rows, _ = cohort(args.bundle, out/"private")
        model, _ = load("m5", args.weights, "cpu")
        report["step"] = "extraction"
        with zipfile.ZipFile(args.bundle) as z:
            if args.pilot:
                subset = rows.iloc[np.linspace(0, len(rows)-1, 24).astype(int)]
                tic = time.monotonic()
                for r in subset.itertuples():
                    require(np.isfinite(encode(audio(z, r), model)).all(), "pilot")
                seconds = time.monotonic()-tic
                report.update(pilot_samples=len(subset), pilot_seconds=seconds,
                              projected_seconds=seconds*len(rows)/len(subset))
                print(report["pilot_seconds"], report["projected_seconds"])
            else:
                report["artifacts"] = {}
                for batch, path, ids in parts(rows, out):
                    if not (path.is_file() and path.with_suffix(".sha256").is_file()):
                        values = np.stack([encode(audio(z, r), model) for r in batch.itertuples()])
                        with path.with_suffix(".tmp").open("wb") as f:
                            np.savez(f, features=values, ids=ids, names=NAMES, source=report["source"], bundle=BUNDLE)
                        path.with_suffix(".tmp").replace(path)
                        path.with_suffix(".sha256").write_text(sha(path))
                    read_part(path, ids)
                    report["artifacts"][path.name] = sha(path)
                    print(batch.index[-1]+1, "/", len(rows), round(time.monotonic()-start, 1), flush=True)
        report.update(step="complete", exit_code=0)
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = time.monotonic()-start
        write_json(out/("pilot.json" if args.pilot else "receipt.json"), report)


if __name__ == "__main__":
    main()
