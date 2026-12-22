"""Additional DSP views for v5. Energy-conditional spectral statistics, no labels."""
import argparse
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.fft import rfft

from src.dsp_core.preprocessing import frame_signal, apply_window
from src.models.fusion import require, sha, write_json
from src.models.fusion_frames import audio, cohort, BUNDLE

PANELS = ("spectrum", "quiet", "active", "contrast", "modulation", "cepstral")
DIMS = (768, 256, 256, 256, 512, 384)
VERSION = "tame-spectra-5.0.0"


def features(signal):
    x = np.asarray(signal, dtype=float)
    x = x-x.mean()
    rms = np.sqrt(np.mean(x*x))
    require(rms > 0 and np.isfinite(rms), "empty audio")
    frames = frame_signal(x/rms, 16000, frame_ms=40, hop_ms=10)
    require(len(frames) >= 10, "too short")
    # 1024 FFT, combine adjacent bins to yield 31.25 Hz bands.
    power = abs(rfft(apply_window(frames), n=1024, axis=1)[:, :512])**2
    power = power.reshape(len(frames), 256, 2).mean(axis=2)
    db = 10*np.log10(np.maximum(power, 1e-9))
    order = np.argsort(np.mean(frames**2, axis=1), kind="stable")
    q = len(order)//4
    quiet = db[order[:q]].mean(0)
    active = db[order[-q:]].mean(0)
    spec = np.r_[db.mean(0), db.std(0), 10*np.log10(power.mean(0)+1e-9)]
    mod = np.r_[np.abs(np.diff(db, axis=0)).mean(0), np.abs(db[8:]-db[:-8]).mean(0)]
    # Log spectrum, 128 real cepstral coefficients including the zeroth.
    cep = rfft(db, axis=1).real[:, :128]/256
    ceps = np.r_[cep.mean(0), cep.std(0), np.abs(np.diff(cep, axis=0)).mean(0)]
    return (spec, quiet, active, active-quiet, mod, ceps)


def read(path, rows):
    require(sha(path) == path.with_suffix(".sha256").read_text().strip(), "spectrum digest")
    with np.load(path, allow_pickle=False) as z:
        require(z["ids"].tolist() == rows.sample_id.astype(str).tolist()
                and z["source"].item() == sha(Path(__file__)) and z["bundle"].item() == BUNDLE,
                "spectral alignment")
        blocks = {k: z[k].astype(float) for k in PANELS}
    for (k, a), d in zip(blocks.items(), DIMS):
        require(a.shape == (len(rows), d) and np.isfinite(a).all(), k)
    return blocks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("outputs/releases/TAME_private_v1.zip"))
    p.add_argument("--output", type=Path, default=Path("outputs/fusion-v5/spectra"))
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    path = out/"features.npz"
    report = dict(version=VERSION, source=sha(Path(__file__)), bundle=BUNDLE,
                  panels=PANELS, dimensions=DIMS, exit_code=1, step="input")
    start = time.monotonic()
    try:
        rows, _ = cohort(args.bundle, out/"private")
        report["step"] = "extract"
        if not path.exists():
            vectors = []
            with zipfile.ZipFile(args.bundle) as z:
                for i, row in enumerate(rows.itertuples()):
                    vectors.append(features(audio(z, row)))
                    if (i+1)%500 == 0:
                        print(i+1, round(time.monotonic()-start, 1), flush=True)
            blocks = {k: np.stack(v).astype("f4") for k, v in zip(PANELS, zip(*vectors))}
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, **blocks, ids=rows.sample_id.astype(str).tolist(), bundle=BUNDLE, source=report["source"])
            path.with_suffix(".tmp").replace(path)
            path.with_suffix(".sha256").write_text(sha(path))
        read(path, rows)
        report.update(samples=len(rows), digest=sha(path), exit_code=0, step="complete")
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["seconds"] = time.monotonic()-start
        write_json(out/"receipt.json", report)


if __name__ == "__main__":
    main()
