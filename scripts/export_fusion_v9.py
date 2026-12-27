"""Validate the frozen V9 run with V8 reuse, then publish aggregate tables only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from scripts.export_fusion_v8 import KEYS, ROOT, fingerprint, validate as validate8
from src.models.fusion import require
from src.models.fusion_frames import cohort
from src.models.fusion_spectra import PANELS

OUT = ROOT/"outputs/fusion-v9"
SEEDS = [42, 142, 242, 342, 442]
VARIANTS = ("speech", "speech_dsp", "rank", "rank_dsp")
BASE = ("ssl", *PANELS)
BLENDS = {"seven": BASE, "dsp_only": PANELS, "orthogonal": BASE,
          **{"plus_"+k: (*BASE, "neural") for k in
             ("lora", "adversary", *(name+"_avg" for name in VARIANTS))}}
NAMES = [*BLENDS, "v8_lora", "v8_adversary", "matched_ridge", "matched_svm", "matched_mlp",
         *(f"{name}_{seed}" for name in VARIANTS for seed in [*SEEDS, "avg"])]


def digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def validate(r, old, ids):
    validate8(old)
    c, z = r["config"], r["results"]
    require(r["step"] == "complete" and r["exit_code"] == 0 and c["stage"] == "formal"
            and r["version"] == c["version"] == "tame-fusion-9.0.0", "stage")
    require(c["plan"] == fingerprint("docs/FUSION_V9_PLAN.md")
            and c["source9"] == {p.name: fingerprint(p) for p in (ROOT/"src/models").glob("fusion_v9*.py")}
            and c["spectra"] == fingerprint("src/models/fusion_spectra.py"), "source")
    require(all(c[k] == old["config"][k] for k in ("source", "bundle", "encoder", "fold", "batch", "seed"))
            and r["fold"] == c["fold"] and r["cache"] == old["cache"]
            and r["score_origin"] == r["frame_origin"] == "v8_verified", "reuse")
    require(old["signature"] == digest([old["config"], old["cache"], old["fold"], ids])
            and r["signature"] == digest([c, r["cache"], r["fold"], r["score_origin"], ids]), "order")
    require(c["epochs"] == 8 and r["completed_seeds"] == c["seeds"] == SEEDS
            and all(type(r[k]) is int and r[k] >= 0 for k in ("trained", "resumed"))
            and r["trained"] + r["resumed"] == 400, "fits")
    require((r["pids"], r["samples"]) == (46, 3542) and z["support"] == old["results"]["support"]
            and z["primary"] == "plus_lora minus seven, cold_auc" and z["reference"] == "seven"
            and z["bootstrap"] == 2000 and z["interval"] == "point,p2.5,p97.5", "design")
    metrics, contrasts = z["metrics"], z["contrasts"]
    require(set(metrics) == set(NAMES) and set(contrasts) == set(NAMES)-{"seven"}, "coverage")
    for name in ("lora", "adversary"):
        require(metrics["v8_"+name] == old["results"]["metrics"][name], "v8 replay")
    require(len(r["blend"]) == 5, "outer")
    for group in r["blend"]:
        require(set(group) == set(BLENDS), "blend")
        for model, w in group.items():
            require(len(w) == len(BLENDS[model]) and all(0 <= x <= 1 for x in w)
                    and abs(sum(w)-1) < 1e-7, "weights")
    for name, m in metrics.items():
        for key, n in (("full_accuracy", 3542), ("cold_accuracy", 772)):
            correct = m[key]*n/100
            require(0 <= correct <= n and abs(correct-round(correct)) < 1e-6, "accuracy")
        for key in KEYS:
            point, low, high = m[key]
            cap = 1 if key.endswith("_auc") else 100
            floor = -100 if key == "fpr_gap_pp" else 0
            require(floor <= low <= high <= cap and floor <= point <= cap, "metric")
            if name != "seven":
                delta, lo, hi = contrasts[name][key]
                require(math.isclose(delta, point-metrics["seven"][key][0], abs_tol=1e-10)
                        and floor-cap <= lo <= hi <= cap-floor, "paired difference")


def write(group, rows):
    with (ROOT/f"docs/fusion_v9_{group}.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(r):
    for group in ("metrics", "contrasts"):
        rows = []
        for name in NAMES if group == "metrics" else NAMES[1:]:
            m = r["results"][group][name]
            row = {"model": name}
            if group == "metrics":
                row.update({k: m[k] for k in ("full_accuracy", "cold_accuracy")})
            else:
                row["reference"] = "seven"
            for k in KEYS:
                row.update(dict(zip((k, k+"_lo", k+"_hi"), m[k], strict=True)))
            rows.append(row)
        write(group, rows)
    weights = []
    for name, labels in BLENDS.items():
        for j, branch in enumerate(labels):
            values = [fold[name][j] for fold in r["blend"]]
            weights.append(dict(model=name, branch=branch, mean=sum(values)/len(values),
                                minimum=min(values), maximum=max(values)))
    write("weights", weights)
    metrics = r["results"]["metrics"]
    rows = []
    for variant in VARIANTS:
        for key in KEYS:
            values = [metrics[f"{variant}_{s}"][key][0] for s in SEEDS]
            rows.append(dict(variant=variant, metric=key, **dict(zip(map(str, SEEDS), values)),
                             minimum=min(values), maximum=max(values),
                             ensemble=metrics[variant+"_avg"][key][0]))
    write("seeds", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    archive = OUT/"v9_complete.json"
    parser.add_argument("receipt", type=Path, nargs="?", default=archive)
    args = parser.parse_args()
    raw = args.receipt.read_bytes()
    r = json.loads(raw)
    old = json.loads((ROOT/"outputs/fusion-v8/receipt_complete.json").read_bytes())
    require(not archive.exists() or archive.read_bytes() == raw, "different archived receipt")
    rows, _ = cohort(ROOT/"outputs/releases/TAME_private_v1.zip", OUT/"private")
    validate(r, old, rows.sample_id.astype(str).tolist())
    if not archive.exists():
        with archive.open("xb") as f:
            f.write(raw)
    export(r)
    print("Verified", len(NAMES), "models", r["trained"], "new fits", r["seconds"], "seconds")
    print("Primary", r["results"]["contrasts"]["plus_lora"]["cold_auc"])


if __name__ == "__main__":
    main()
