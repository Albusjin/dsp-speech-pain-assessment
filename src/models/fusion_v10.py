"""V10: restrict training, including preprocessing, stacking and cutoffs, to each panel."""
import argparse
import json
from pathlib import Path
import platform
import time
import zipfile

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import signal
from scipy.fft import rfft
from threadpoolctl import threadpool_limits

from scripts.dsp_condition_check import crossfit
from src.models import fusion_v7 as v7, fusion_frames as frames
from src.models.fusion import binary_threshold, fold_version, membership, pid_ridge, require, sha, write_json

PLAN = Path("docs/FUSION_V10_PLAN.md")
KEYS = ("ssl", *v7.dsp.PANELS)
PANELS = dict(ssl=("ssl",), seven=KEYS, dsp=KEYS[1:], noquiet=tuple(k for k in KEYS if k != "quiet"))
FIELDS = ["sample_id", "pid", "target", "condition"]
ROOT = Path("outputs/fusion-v10")
ARCHIVES = {
    "dsp-ablation-v1": ("41c4443dcfa4bee304e66d4f1efa83555be25a6a72c8e46ed04bd750551b6395",
                        dict(ssl="all_ssl", seven="all_seven", drop_ssl="all_dsp", drop_quiet="all_noquiet")),
    "dsp-condition-check-v1": ("60e550353ad6095cdd857049d9a4790536bfe5c8916b1944e1d017d4c8b78d46",
                              dict(quiet_water="water_quiet", quiet_m1="m1_quiet", raw_m1="m1_raw", seven="verify"))
}


def cold_mask(rows):
    cold = rows[rows.condition.eq("cold")]
    eligible = cold.groupby("pid").target.nunique()
    return (rows.pid.isin(eligible[eligible.eq(2)].index) & rows.condition.eq("cold")).to_numpy()


def demean(a, pid):
    _, group, n = np.unique(pid, return_inverse=True, return_counts=True)
    sums = np.zeros((len(n), a.shape[1]))
    np.add.at(sums, group, a)
    return a-(sums/n[:, None])[group]


def train_fold(rows, role, blocks, eligible, i, name, centered=False):
    """OOF validation never uses other ineligible rows. Test all held-out utterances."""
    inside, test = (role >= 0) & eligible, role == -1
    require(set(role) == {-1, 0, 1, 2} and set(role[inside]) == {0, 1, 2}, "roles")
    scores = {k: np.full(len(rows), np.nan) for k in KEYS}
    for j in (0, 1, 2, -1):
        tr = inside & (role != j)
        va = test if j == -1 else inside & (role == j)
        pid = rows.pid[tr].to_numpy()
        y = rows.target[tr].to_numpy(int)
        require(set(pid).isdisjoint(rows.pid[va]) and set(y) == {0, 1}, "train/validation")
        if centered:
            y = (demean((2*y-1)[:, None], pid).ravel()+1)/2
        for k in KEYS:
            a, b = v7.normalized(blocks[k], tr, va)
            coef, bias = pid_ridge(demean(a, pid) if centered else a, y, pid, 1.)
            scores[k][va] = b@coef+bias
    meta = dict(fold=i, train_people=rows.pid[inside].nunique(), train_rows=inside.sum(),
                positives=rows.target[inside].sum(), weights={})
    parts = []
    for model, keys in PANELS.items():
        if centered and model not in ("ssl", "seven"):
            continue
        a, b = [np.column_stack([scores[k][idx] for k in keys]) for idx in (inside, test)]
        require(np.isfinite(a).all() and np.isfinite(b).all(), "OOF coverage")
        if len(keys) == 1:
            s, z, w = a[:, 0], b[:, 0], [1.]
        else:
            s, z, w = v7.blend(rows[inside], a, b)
        meta["weights"][model] = dict(zip(keys, w))
        cut = binary_threshold(rows.loc[inside, ["pid", "target"]], s, 0.)
        parts.append(rows.loc[test, FIELDS].assign(model=name+"_"+model, fold=i, score=z,
                                                   threshold=cut, prediction=(z >= cut).astype(int)))
    return pd.concat(parts), meta


def highpass(x):
    y = signal.sosfiltfilt(v7.wav.FILTERS["hp150"], x).astype("f4").astype(float)
    return y-y.mean()


def windows(y):
    return np.lib.stride_tricks.sliding_window_view(y, 640)[::160]


def spectrum(w, scale):
    p = abs(rfft(w*np.hamming(640), 1024, axis=1)[:, :32])**2
    return 10*np.log10(np.maximum(p.reshape(len(w), 16, 2).mean(2)/scale, 1e-9))


def acoustics(x):
    require(len(x) >= 3200+640+3*160, "short clip")
    y = highpass(x)
    ms = np.mean(y*y)
    require(ms > 0, "zero energy")
    w = windows(np.pad(y, (0, -len(y) % 160)))
    mid = windows(y[1600:-1600])

    def quiet(w):
        return w[np.argsort(np.mean(w*w, axis=1), kind="stable")[:len(w)//4]]

    q = quiet(w)
    edge = np.vstack([windows(y[:1600]), windows(y[-1600:])])
    # No filter state, DC removal or RMS from the middle of the utterance.
    ends = np.stack([highpass(x[:1600]), highpass(x[-1600:])])
    local = np.vstack([windows(e) for e in ends])
    return dict(quiet=spectrum(q, ms).mean(0), raw=spectrum(q, 1.).mean(0),
                edge=spectrum(edge, ms).mean(0), middle=spectrum(quiet(mid), ms).mean(0),
                local=spectrum(local, max(np.mean(ends**2), 1e-16)).mean(0),
                rms=np.array([10*np.log10(ms)]))


def prior(folds, info):
    parts = []
    for folder, (digest, names) in ARCHIVES.items():
        path = Path("outputs")/folder/"private_predictions.csv"
        obj = json.loads((path.parent/"receipt.json").read_bytes())
        require(sha(path) == obj["predictions"] == digest and obj["fold"] == fold_version(folds)
                and obj["exit_code"] == 0, "prior predictions")
        info["reuse"][folder] = digest
        g = pd.read_csv(path, dtype={"pid": str, "sample_id": str}, float_precision="round_trip")
        g = g[g.model.isin(names)].copy()
        parts.append(g.assign(model=g.model.map(names)))
    data = pd.concat(parts, ignore_index=True)
    a, b = [data[data.model.eq(k)].sort_values("sample_id") for k in ("all_seven", "verify")]
    require(np.array_equal(a.sample_id, b.sample_id) and np.array_equal(a.prediction, b.prediction)
            and np.allclose(a.score, b.score, rtol=0, atol=1e-12), "prior seven disagreement")
    return data[data.model.ne("verify")]


def audit(data, rows, folds):
    expected = rows[FIELDS].assign(fold=rows.pid.map(folds[folds.inner_fold.eq(-1)].set_index("pid").outer_fold))
    expected = expected.sort_values("sample_id")
    for k, g in data.groupby("model"):
        g = g.sort_values("sample_id")
        require(all(np.array_equal(g[c], expected[c]) for c in expected) and g.sample_id.is_unique
                and np.isfinite(g[["threshold", "score"]]).all().all()
                and g.score.ge(g.threshold).eq(g.prediction).all(), "alignment "+k)


def run(out):
    start = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    rows, folds = frames.cohort(v7.wav.ARCHIVE, out/"private")
    info = dict(plan=sha(PLAN), source=sha(Path(__file__)), seed=42, fold=fold_version(folds),
                bundle=frames.BUNDLE, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, reuse={},
                dependencies={p: sha(Path(p)) for p in ("scripts/dsp_condition_check.py",
                    "src/models/fusion_v5.py", "src/models/fusion.py", "src/models/estimators.py",
                    "src/models/fusion_v7.py", "src/models/fusion_frames.py")}, steps={})
    parts = [prior(folds, info)]
    cache, _ = v7.inputs(rows, 4, info)
    blocks = v7.split(cache[:, v7.VIEWS.index("hp150")])
    del cache
    cold = cold_mask(rows)
    paired = rows.pid.isin(rows.pid[cold]).to_numpy()
    require((rows.pid[cold].nunique(), cold.sum(), rows.target[cold].sum()) == (20, 772, 510), "cold panel")
    for name, keep in (("cold", cold), ("paired", paired), ("center", cold)):
        info["steps"][name] = []
        for i in range(5):
            role = rows.pid.map(membership(folds, i)).to_numpy()
            g, meta = train_fold(rows, role, blocks, keep, i, name, name == "center")
            parts.append(g)
            info["steps"][name].append(meta)
        print("Complete", name, keep.sum(), "rows in training pool", flush=True)
    features = []
    with zipfile.ZipFile(v7.wav.ARCHIVE) as z:
        for n, row in enumerate(rows.itertuples(), 1):
            features.append(acoustics(frames.audio(z, row)))
            if n % 1000 == 0:
                print("Segments", n, flush=True)
    panels = {k: np.stack([f[k] for f in features]) for k in features[0]}
    q = panels["quiet"]
    info["quiet_error"] = np.max(abs(q-blocks["quiet"][:, :16]))
    require(info["quiet_error"] <= 2e-5, "low bands differ from archive")
    np.savez_compressed(out/"private_features.npz", ids=rows.sample_id.astype(str).tolist(), **panels)
    panels.update(first3=q[:, :3], last13=q[:, 3:], shape=q-q.mean(1, keepdims=True))
    for k, x in panels.items():
        if k == "quiet":
            continue
        cols = ["f_"+str(i) for i in range(x.shape[1])]
        temp = pd.concat([rows[FIELDS], pd.DataFrame(x, columns=cols)], axis=1)
        parts.append(crossfit(temp, folds, cols, "water").assign(model="water_"+k))
    data = pd.concat(parts, ignore_index=True)
    audit(data, rows, folds)
    require(data.model.nunique() == 25, "model count")
    data.to_csv(out/"private_predictions.csv", index=False)
    info.update(exit_code=0, seconds=time.monotonic()-start, models=data.model.nunique(),
                predictions=sha(out/"private_predictions.csv"), features=sha(out/"private_features.npz"))
    write_json(out/"receipt.json", info)
    print(info["models"], "models audited in", round(info["seconds"], 2), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT)
    with threadpool_limits(2):
        run(parser.parse_args().out)
