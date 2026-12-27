"""Exploratory phonation and frame-type controls on the 80 Hz high-pass signal."""
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import rfft, irfft

from src.models import fusion_v7_audio as wav
from src.models.fusion import require, sha, write_json

DEST = wav.ROOT/"voice.npz"
TYPES = ("quiet", "aperiodic", "periodic")
PARAMETERS = ("F0_st", "HNR_dB", "CPP_proxy_dB", "F1_Hz", "F2_Hz", "F3_Hz")
NAMES = [k+"_"+s for k in PARAMETERS for s in ("median", "iqr")] + ["jitter", "shimmer"]


def summary(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    if not len(a):
        return [np.nan, np.nan]
    l, m, h = np.quantile(a, [.25, .5, .75])
    return [m, h-l]


def frame_features(x):
    labels = wav.segment(x)
    w = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    p = abs(rfft(w*np.hamming(640), n=1024))**2
    db = 10*np.log10(p[:, :512].reshape(len(p), 256, 2).mean(2)+1e-12)
    # Log-power real cepstrum, dB peak above a fitted linear baseline, unsmoothed.
    c = irfft(np.log(p[labels == 2]+1e-12), n=1024)[:, 40:229]
    logc = 10*np.log10(c*c+1e-16)
    t = np.arange(logc.shape[1], dtype=float)
    t -= t.mean()
    line = logc.mean(1, keepdims=True)+(logc*t).sum(1, keepdims=True)*t/(t@t)
    peak = np.argmax(logc, axis=1)
    cpp = (logc-line)[np.arange(len(peak)), peak]
    spec = [db[labels == i].mean(0) if np.any(labels == i) else np.full(256, np.nan)
            for i in range(3)]
    return np.stack(spec), cpp, np.bincount(labels, minlength=3)


def features(x):
    import parselmouth as pm
    from parselmouth.praat import call
    x = signal.sosfiltfilt(wav.FILTERS["hp80"], x)
    spectra, cpp, counts = frame_features(x)
    snd = pm.Sound(x, wav.FS)
    pitch = snd.to_pitch(time_step=.01, pitch_floor=70, pitch_ceiling=400)
    f0 = pitch.selected_array["frequency"]
    hnr = snd.to_harmonicity_cc(time_step=.01, minimum_pitch=70).values.ravel()
    formants = snd.to_formant_burg(time_step=.01, maximum_formant=5000)
    times = pitch.xs()[f0 > 0]
    params = [12*np.log2(f0[f0 > 0]/100), hnr[hnr > -200], cpp]
    params.extend([[formants.get_value_at_time(i, t) for t in times] for i in (1, 2, 3)])
    values = [v for param in params for v in summary(param)]
    points = call([snd, pitch], "To PointProcess (cc)")
    limits = (0., 0., .0025, 1/70, 1.3)
    values.extend([call(points, "Get jitter (local)", *limits),
                   call([snd, points], "Get shimmer (local)", *limits, 1.6)])
    return spectra, np.asarray(values), counts


def main():
    import parselmouth as pm
    start = time.monotonic()
    require(not DEST.exists(), "preserve voice")
    rows, _ = wav.frames.cohort(wav.ARCHIVE, wav.ROOT/"speech")
    blocks = []
    with zipfile.ZipFile(wav.ARCHIVE) as z:
        for i, r in enumerate(rows.itertuples(), 1):
            blocks.append(features(wav.frames.audio(z, r)))
            if i % 500 == 0:
                print(i, round(time.monotonic()-start, 1), flush=True)
    spectra, params, counts = map(np.stack, zip(*blocks))
    require(not np.isinf(params).any() and np.isfinite(params).any(0).all(), "parameter check")
    np.savez(DEST, spectra=spectra, params=params, counts=counts, ids=rows.sample_id.astype(str).tolist())
    write_json(DEST.with_suffix(".json"), dict(voice=sha(DEST), source=sha(Path(__file__)),
               meta=wav.source(), names=NAMES, missing=np.isnan(params).sum(0).tolist(),
               pm=pm.__version__, seconds=time.monotonic()-start, exit_code=0))


if __name__ == "__main__":
    main()
