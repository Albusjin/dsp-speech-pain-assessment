"""Exploratory whole-sentence narrowband controls. No cohort-derived fixed frequencies."""
import time
import zipfile
import json
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from scipy.ndimage import maximum_filter1d

from src.models.fusion_frames import audio
from src.models.fusion_v6 import (ROOT, ARCHIVE, cohort, membership, require, paired_gap,
                                   sha, write_json, v5)
from src.models.fusion_v6_dsp import db

LINES = ROOT/"lines"
PLAN = Path("docs/FUSION_V6_FOLLOWUP.md")
HZ = np.arange(20, 7900)


def prominence(x):
    nfft = 16000*int(np.ceil(len(x)/16000))
    win = np.hanning(len(x))
    p = db(np.abs(rfft((x-x.mean())*win, n=nfft)[::nfft//16000]/win.sum())**2)
    base = np.mean([p[HZ+d] for d in (*range(-10, -4), *range(5, 11))], axis=0)
    return p[HZ], p[HZ]-base


def spectrum(x):
    n = next_fast_len(len(x))
    return rfft(x, n=n), rfftfreq(n, 1/16000), n


def filter_signal(x, mask, attenuation):
    ft, freq, n = spectrum(x)
    return irfft(ft*np.where(mask(freq), attenuation, 1.), n=n)[:len(x)]


def denoise(x, level):
    marked = maximum_filter1d((level > 12) & (level == maximum_filter1d(level, 5)), 5)
    return filter_signal(x, lambda f: np.interp(f, HZ, marked.astype(float), left=0, right=0) >= .5, .1)


def select_band(level, training):
    delta = paired_gap(level, training)
    # One 10 Hz block containing the strongest training-only local contrast.
    k = np.argmax(abs(delta.mean(0))/(delta.std(0)+1e-6))
    return int(HZ[k]//10*10)


def placebo(edge):
    return 20+(edge-20+200)%len(HZ)


def main():
    start = time.monotonic()
    rows, folds = cohort(ARCHIVE, ROOT/"private")
    LINES.mkdir(exist_ok=False)
    info = dict(source=sha(Path(__file__)), plan=sha(PLAN), artifacts={}, bands=[], exit_code=1)
    with zipfile.ZipFile(ARCHIVE) as z:
        waves = [audio(z, row).astype(float) for row in rows.itertuples()]
    power, level = [np.asarray(v, dtype="f4") for v in zip(*(prominence(x) for x in waves))]
    path = LINES/"scan.npz"
    np.savez(path, power=power, level=level, ids=rows.sample_id.astype(str).tolist())
    info["artifacts"][path.name] = sha(path)
    for i in range(5):
        roles = rows.pid.map(membership(folds, i)).to_numpy()
        choices = []
        for j in (0, 1, 2, -1):
            tr = (roles >= 0) & (roles != j)
            choices.append(select_band(level[tr], rows.loc[tr]))
        info["bands"].append(choices)
    edges = sorted(set(np.ravel(info["bands"]).tolist()))
    filters = ["sham", "clip"]+sorted(set(edges+[placebo(k) for k in edges]))
    print("bands", info["bands"], flush=True)
    for edge in filters:
        def change(x, lev):
            if edge == "sham":
                return filter_signal(x, lambda f: f < 0, 1.)
            if edge == "clip":
                return denoise(x, lev)
            return filter_signal(x, lambda f: (f >= edge) & (f < edge+10), 0.)
        result = [v5.features(change(x, lev)) for x, lev in zip(waves, level)]
        path = LINES/f"{edge}.npz"
        np.savez(path, **{k: np.stack(v).astype("f4") for k, v in zip(v5.PANELS, zip(*result))},
                 ids=rows.sample_id.astype(str).tolist())
        info["artifacts"][path.name] = sha(path)
        print(edge, round(time.monotonic()-start, 1), flush=True)
        write_json(LINES/"receipt.json", info)
    info.update(exit_code=0, seconds=time.monotonic()-start)
    write_json(LINES/"receipt.json", info)


if __name__ == "__main__":
    main()
