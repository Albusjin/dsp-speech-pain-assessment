"""Matched waveform interventions for frozen L0 and DSP. No condition or ratings."""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy
from scipy import signal
from scipy.fft import rfft, irfft

from src.models import fusion_frames as frames, fusion_spectra as dsp
from src.models.fusion import require, sha, write_json
from src.models.fusion_v6_dsp import ARCHIVE

ROOT = Path("outputs/fusion-v7")
PLAN = Path("docs/FUSION_V7_PLAN.md")
VIEWS = ("hp150", "hp80", "hp300", "phone", "suppress", "voiced")
FS = 16000
FILTERS = {k: signal.butter(6, f, typ, fs=FS, output="sos")
           for k, f, typ in (("hp80", 80, "high"), ("hp150", 150, "high"),
                             ("hp300", 300, "high"), ("phone", (300, 3400), "bandpass"))}


def segment(x):
    """40 ms energy and normalized autocorrelation. Silence is a relative proxy."""
    w = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    e = np.mean(w*w, axis=1)
    ac = irfft(abs(rfft(w, 1024))**2, 1024)[:, 40:229]
    cs = np.c_[np.zeros(len(w)), np.cumsum(w*w, axis=1)]
    lags = np.arange(40, 229)
    den = np.sqrt(cs[:, 640-lags]*np.maximum(cs[:, -1:]-cs[:, lags], 0))
    periodicity = (ac/(den+1e-14)).max(axis=1)
    active = e > np.quantile(e, .95)*.01
    return np.where(active, 1+(periodicity >= .55).astype(int), 0)


def suppress(x):
    _, _, z = signal.stft(x, FS, nperseg=640, noverlap=480)
    p = abs(z)**2
    floor = np.quantile(p, .15, axis=1, keepdims=True)
    gain = np.maximum(1-2*floor/(p+1e-16), .08)
    return signal.istft(z*gain, FS, nperseg=640, noverlap=480)[1][:len(x)]


def waveforms(x):
    bank = {k: signal.sosfiltfilt(f, x) for k, f in FILTERS.items()}
    labels = segment(bank["hp80"])
    keep = labels == 2
    # Preserve timing and fade boundaries. Empty gate gives a constant zero waveform.
    gate = np.interp(np.arange(len(x)), 320+160*np.arange(len(keep)), keep.astype(float))
    bank.update(suppress=suppress(x), voiced=x*gate)
    return np.stack([bank[k] for k in VIEWS]).astype("f4"), np.bincount(labels, minlength=3)


def extract(x, model):
    import torch
    waves, counts = waveforms(x)
    with torch.inference_mode():
        t = torch.from_numpy(waves)
        t = (t-t.mean(1, keepdim=True))/torch.sqrt(t.var(1, unbiased=False, keepdim=True)+1e-7)
        h = model(t).last_hidden_state
        ssl = torch.cat([h.mean(1), h.std(1, unbiased=False)], dim=1).numpy()
    spec = [np.concatenate(dsp.features(y)) if y.any() else np.zeros(sum(dsp.DIMS)) for y in waves]
    return np.column_stack([ssl, spec]).astype("f4"), counts


def source():
    return dict(version="tame-v7.0", bundle=frames.BUNDLE, views=list(VIEWS), plan=sha(PLAN),
                audio=sha(Path(__file__)), frames=sha(Path(frames.__file__)), dsp=sha(Path(dsp.__file__)),
                model=json.loads(json.dumps(frames.MODELS["m5"])), numpy=np.__version__, scipy=scipy.__version__)


def read(path, ids, signature):
    require(sha(path) == path.with_suffix(".sha256").read_text().strip(), "v7 chunk digest")
    with np.load(path, allow_pickle=False) as z:
        require(z["ids"].tolist() == ids and z["signature"].item() == signature, "chunk identity")
        a, n = z["features"], z["counts"]
        require(a.shape == (len(ids), len(VIEWS), 1536+sum(dsp.DIMS)) and a.dtype == np.float32
                and np.isfinite(a).all() and n.shape == (len(ids), 3) and (n >= 0).all(), "block")
        return a, n


def main():
    import torch
    import transformers
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--total", type=int, default=1)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    require(0 <= args.shard < args.total <= 36, "shard")
    torch.set_num_threads(args.threads)
    dest = ROOT/"chunks"
    dest.mkdir(exist_ok=True, parents=True)
    tag = "pilot" if args.pilot else f"part_{args.shard}_{args.total}"
    meta = dict(**source(), torch=str(torch.__version__), transformers=transformers.__version__,
                device="cpu", threads=args.threads)
    sig = json.dumps(meta, sort_keys=True)
    info = dict(meta=meta, exit_code=1, chunks={})
    start = time.monotonic()
    try:
        rows, _ = frames.cohort(ARCHIVE, ROOT/tag)
        model, _ = frames.load("m5", Path("outputs/fusion-v3/weights/m5"), "cpu")
        with zipfile.ZipFile(ARCHIVE) as z:
            if args.pilot:
                subset = rows.iloc[np.linspace(0, len(rows)-1, 24).astype(int)]
                tic = time.monotonic()
                for r in subset.itertuples():
                    a, n = extract(frames.audio(z, r), model)
                    require(np.isfinite(a).all() and n.sum() > 0, "pilot")
                info.update(pilot_n=len(subset), projected_seconds=(time.monotonic()-tic)*len(rows)/len(subset))
                print(info["projected_seconds"])
            else:
                for i in range(100*args.shard, len(rows), 100*args.total):
                    path = dest/f"wav_{i:04}.npz"
                    batch = rows.iloc[i:i+100]
                    ids = batch.sample_id.astype(str).tolist()
                    if not (path.exists() and path.with_suffix(".sha256").exists()):
                        feats, counts = zip(*(extract(frames.audio(z, r), model) for r in batch.itertuples()))
                        with path.with_suffix(".tmp").open("wb") as f:
                            np.savez(f, ids=ids, signature=sig, features=feats, counts=counts)
                        path.with_suffix(".tmp").replace(path)
                        path.with_suffix(".sha256").write_text(sha(path))
                    read(path, ids, sig)
                    info["chunks"][path.name] = sha(path)
                    print(i, round(time.monotonic()-start, 1), flush=True)
        info["exit_code"] = 0
    except Exception as exc:
        info["error_type"] = type(exc).__name__
        raise
    finally:
        write_json(ROOT/(tag+".json"), dict(info, seconds=time.monotonic()-start))


if __name__ == "__main__":
    main()
