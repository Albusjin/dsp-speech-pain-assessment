"""Speaker-paired, fixed-prediction inference. No individual data in returned reports."""
import numpy as np
from scipy.stats import rankdata

from src.models.evaluation import subject_components, score_components
from src.models.fusion import require


def draws(n):
    return np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)/n


def auc(g, positive):
    y = np.asarray(positive, dtype=bool)
    n = y.sum()
    require(0 < n < len(y), "both_classes")
    return (rankdata(g.score)[y].sum()-n*(n+1)/2)/(n*(len(y)-n))


def estimate(a):
    require(np.isfinite(a).all(), "bootstrap")
    return np.r_[a[0], np.quantile(a[1:], [.025, .975])].tolist()


def average(values):
    a = np.asarray(values)
    return np.r_[a.mean(), draws(len(a))@a]


def balanced(g):
    mat = subject_components(g.rename(columns={"target": "y_true", "prediction": "y_pred"}), (0, 1))
    return 100*score_components(np.vstack([mat.mean(0), draws(len(mat))@mat]), (0, 1))


def summarize(data, smoke):
    table, samples = {}, {}
    support = order = None
    for k, g in data.groupby("model"):
        g = g.sort_values("sample_id")
        current = g[["sample_id", "pid", "target", "condition", "fold"]].reset_index(drop=True)
        if order is None:
            order = current
        require(current.equals(order) and g.sample_id.is_unique and g.groupby("pid").fold.nunique().eq(1).all()
                and g.score.ge(g.threshold).eq(g.prediction).all(), "alignment")
        cold = g[g.condition.eq("cold")]
        cold = cold[cold.groupby("pid").target.transform("nunique").eq(2)]
        low = g[g.target.eq(0)]
        low = low[low.groupby("pid").condition.transform("nunique").eq(2)]
        support = [g.pid.nunique(), len(g), g.target.sum(), cold.pid.nunique(), len(cold),
                   cold.target.sum(), low.pid.nunique(), len(low)]
        if not smoke:
            require(support == [46, 3542, 1331, 20, 772, 510, 20, 1133], "support")
        p = low.groupby(["pid", "condition"]).prediction.mean().unstack()
        s = dict(full_BA=balanced(g), cold_BA=balanced(cold),
                 cold_auc=average([auc(t, t.target) for _, t in cold.groupby("pid", sort=True)]),
                 condition_auc=average([auc(t, t.condition.eq("cold")) for _, t in low.groupby("pid", sort=True)]),
                 fpr_gap_pp=average(100*(p.cold-p.warm)))
        samples[k] = s
        table[k] = dict(full_accuracy=100*g.prediction.eq(g.target).mean(),
                        cold_accuracy=100*cold.prediction.eq(cold.target).mean(),
                        **{name: estimate(a) for name, a in s.items()})
    changes = {k: {name: estimate(a-samples["lora"][name]) for name, a in s.items()}
               for k, s in samples.items() if k != "lora"}
    return dict(metrics=table, reference="lora", contrasts=changes, support=list(map(int, support)),
                primary="lora_dsp minus lora, cold_auc", bootstrap=2000, interval="point,p2.5,p97.5")
