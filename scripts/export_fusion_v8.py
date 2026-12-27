"""Verify the complete Colab receipt and export only aggregate model metrics."""
import csv
import hashlib
import json
import math
from pathlib import Path

from src.models.fusion import require
from src.models.fusion_frames import BUNDLE, MODELS

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["lora", "lora_dsp", "mean", "attention", "partial", "nrs", "adversary", "joint"]
KEYS = ("full_BA", "cold_BA", "cold_auc", "condition_auc", "fpr_gap_pp")


def fingerprint(name):
    return hashlib.sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def validate(r):
    c, z = r["config"], r["results"]
    ref = json.loads((ROOT/"src/models/fusion_ref.json").read_text())
    require(r["exit_code"] == 0 and r["step"] == "complete" and c["stage"] == "formal"
            and c["version"] == r["version"] == "tame-fusion-8.0.0", "stage")
    require(c["bundle"] == BUNDLE and c["fold"] == r["fold"] == ref["fold"]
            and c["encoder"] == list(MODELS["m5"]), "inputs")
    require(c["plan"] == fingerprint("docs/FUSION_V8_PLAN.md") and
            c["source"] == {p.name: fingerprint(p) for p in (ROOT/"src/models").glob("fusion_v8*.py")},
            "source")
    require((c["seed"], c["batch"], c["epochs"], r["pids"], r["samples"]) == (42, 32, 3, 46, 3542)
            and z["support"] == [46, 3542, 1331, 20, 772, 510, 20, 1133], "support")
    require(r["models"] == NAMES and set(z["metrics"]) == set(NAMES)
            and set(z["contrasts"]) == set(NAMES[1:]) and z["reference"] == "lora"
            and z["bootstrap"] == 2000 and z["primary"] == "lora_dsp minus lora, cold_auc", "design")
    for k in NAMES:
        m = z["metrics"][k]
        for key, n in (("full_accuracy", 3542), ("cold_accuracy", 772)):
            require(0 <= m[key] <= 100 and abs(m[key]*n/100-round(m[key]*n/100)) < 1e-6, "count")
        for key in KEYS:
            point, lo, hi = m[key]
            limit = 1 if key.endswith("_auc") else 100
            lower = -100 if key == "fpr_gap_pp" else 0
            require(lower <= lo <= hi <= limit and lower <= point <= limit, "metric")
            if k != "lora":
                delta, left, right = z["contrasts"][k][key]
                require(math.isclose(delta, point-z["metrics"]["lora"][key][0], abs_tol=1e-10)
                        and math.isfinite(left) and math.isfinite(right) and left <= right, "contrast")


def main():
    path = ROOT/"outputs/fusion-v8/receipt_complete.json"
    r = json.loads(path.read_text(encoding="utf8"))
    validate(r)
    for group in ("metrics", "contrasts"):
        records = []
        for k in NAMES if group == "metrics" else NAMES[1:]:
            m = r["results"][group][k]
            row = {"model": k}
            if group == "metrics":
                row.update({key: m[key] for key in ("full_accuracy", "cold_accuracy")})
            else:
                row["reference"] = "lora"
            for key in KEYS:
                row.update(dict(zip((key, key+"_lo", key+"_hi"), m[key], strict=True)))
            records.append(row)
        with (ROOT/f"docs/fusion_v8_{group}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print("Verified", r["config"]["device"], r["seconds"], r["results"]["contrasts"]["lora_dsp"]["cold_auc"])


if __name__ == "__main__":
    main()
