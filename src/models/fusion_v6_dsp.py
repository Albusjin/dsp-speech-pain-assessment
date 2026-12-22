"""TAME v6: single-utterance, label-free STFT views and noise diagnostics."""
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft

from src.models.fusion import require, sha, write_json
from src.models.fusion_frames import audio, BUNDLE, cohort

ROOT = Path("outputs/fusion-v6")
ARCHIVE = Path("outputs/releases/TAME_private_v1.zip")
CACHE = ROOT/"features.npz"


def db(x):
    return 10*np.log10(np.maximum(x, 1e-14))


def stats(x):
    return np.r_[x.mean(0), x.std(0)]


def describe(p, valid):
    """Frame probabilities; keep pairs adjacent in real time for dynamics."""
    logp = db(p)
    f = np.arange(256)/255
    env = logp.reshape(len(p), 32, 8).mean(2)
    cep = irfft(logp, n=512, axis=1)[:, 32:229]  # 2–14.25 ms
    flux = np.linalg.norm(np.diff(np.sqrt(p), axis=0), axis=1)
    adj = valid[1:] & valid[:-1]
    flux = flux[adj] if adj.any() else np.zeros(1)
    shape = np.column_stack([-(p*logp).sum(1)/db(256), (p*f).sum(1),
                             (logp*(f-.5)).mean(1)/np.var(f),
                             cep.max(1), cep.argmax(1)+32,
                             logp.max(1)-np.median(logp, axis=1)])
    s = shape[valid]
    delta = np.abs(np.diff(env, axis=0))[adj]
    if not len(delta):
        delta = np.zeros((1, 32))
    windows = np.array_split(s, 3) if len(s) >= 3 else [s]*3
    return np.concatenate([stats(env[valid]), stats(delta),
                           np.percentile(delta, 95, axis=0), stats(s),
                           np.percentile(s, [5, 50, 95], axis=0).ravel(),
                           s.max(0)-np.median(s, axis=0),
                           np.concatenate([a.mean(0) for a in windows]),
                           np.percentile(flux, [10, 50, 90, 99, 100])])


def features(signal):
    x = np.asarray(signal, float)
    x = x-x.mean()
    require(len(x) >= 1280 and np.mean(x*x) > 0, "invalid waveform")
    result = {}
    for ms in (20, 40, 80):
        n = ms*16
        frames = np.lib.stride_tricks.sliding_window_view(x, n)[::160]
        window = np.hamming(n)
        fft = 2048 if ms == 80 else 1024
        power = abs(rfft(frames*window, n=fft, axis=1)[:, :fft//2]/window.sum())**2
        p = power.reshape(len(frames), 256, -1).mean(2)
        energy = np.mean(frames**2, axis=1)
        voice = energy >= energy.max()*.01
        floor = np.percentile(p, 10, axis=0)
        sub = np.maximum(p-1.5*floor, .02*p)
        norm = sub/np.maximum(sub.sum(1, keepdims=True), 1e-18)
        result[f"clean{ms}"] = stats(db(norm[voice]))
        result[f"shape{ms}"] = describe(norm, voice)
        if ms != 40:
            continue
        silence = energy <= energy.max()*10**(-3.5)
        order = np.argsort(energy, kind="stable")
        bottom = order[:max(1, len(order)//20)]
        low = order[:max(1, len(order)//4)]
        relative = db(p/np.mean(x*x))
        result.update(silence=relative[silence].mean(0) if silence.any() else np.full(256, np.nan),
                      bottom=relative[bottom].mean(0), low=relative[low].mean(0),
                      voice=relative[voice].mean(0), raw_voice=stats(relative[voice]),
                      voice_norm=stats(db(p[voice]/p[voice].sum(1, keepdims=True))),
                      floor=db(floor/np.mean(x*x)), sub=stats(db(sub[voice]/np.mean(x*x))),
                      relative=relative[voice].mean(0)-relative[low].mean(0),
                      absolute=db(power[bottom]).mean(0), loud=db(power[voice]).mean(0),
                      coverage=np.array([len(energy), silence.sum(), voice.sum()]))
    return result


def read(rows):
    require(sha(CACHE) == CACHE.with_suffix(".sha256").read_text().strip(), "feature digest")
    with np.load(CACHE, allow_pickle=False) as f:
        require(f["ids"].tolist() == rows.sample_id.astype(str).tolist()
                and f["source"].item() == sha(Path(__file__)) and f["bundle"].item() == BUNDLE,
                "feature alignment")
        return {k: f[k].astype(float) for k in f.files if k not in ("ids", "source", "bundle")}


def main():
    start = time.monotonic()
    require(not CACHE.exists(), "preserve existing features")
    rows, _ = cohort(ARCHIVE, ROOT/"private")
    data = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for i, row in enumerate(rows.itertuples(), 1):
            data.append(features(audio(z, row)))
            if i % 500 == 0:
                print(i, round(time.monotonic()-start, 1), flush=True)
    blocks = {k: np.stack([d[k] for d in data]).astype("f4") for k in data[0]}
    for k, v in blocks.items():
        require(np.isfinite(v).all() or (k == "silence" and
                np.array_equal(np.isnan(v).all(1), blocks["coverage"][:, 1] == 0)), k)
    np.savez(CACHE, **blocks, source=sha(Path(__file__)), bundle=BUNDLE,
             ids=rows.sample_id.astype(str).tolist())
    CACHE.with_suffix(".sha256").write_text(sha(CACHE))
    read(rows)
    info = dict(n=len(rows), missing_silence=int((blocks["coverage"][:, 1] == 0).sum()),
                seconds=time.monotonic()-start, digest=sha(CACHE))
    write_json(ROOT/"extract.json", info)
    print(info)


if __name__ == "__main__":
    main()
