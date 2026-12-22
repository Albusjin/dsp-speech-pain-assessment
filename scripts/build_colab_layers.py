"""Build the self-contained L0-L12 SSL layer probing archive and Colab notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

VERSION = "analysis-b-ssl-layers-1.0.0"
RELEASES = Path("outputs/releases")
RELEASES.mkdir(parents=True, exist_ok=True)
ARCHIVE = RELEASES / f"{VERSION}.zip"
NOTEBOOK = RELEASES / "TAME_SSL_Layers_Colab.ipynb"

SRC_FILES = [
    "src/__init__.py",
    *[
        f"src/models/{module}.py"
        for module in (
            "__init__",
            "splits",
            "cohort",
            "estimators",
            "evaluation",
            "folds",
            "panels",
            "synthetic",
            "ssl_layers",
        )
    ],
]
REQUIREMENTS = (
    "transformers==4.57.3\n"
    "huggingface-hub==0.36.0\n"
    "tokenizers==0.22.1\n"
    "torch>=2.6\n"
    "numpy==2.2.6\n"
    "scipy==1.15.3\n"
    "scikit-learn==1.7.2\n"
    "pandas==2.3.3\n"
    "pyarrow==20.0.0\n"
    "fsspec==2025.3.2\n"
)
README = """# TAME SSL L0-L12 Layer Probing (`analysis-b-ssl-layers-1.0.0`)

Reuses the frozen `TAME_private_v1.zip` input bundle (SHA-256:
`571c44fb28c2c0c6fce08c1f0c601cfa89e6deb033ba6da17c9e1f7e12b83304`) and
pre-downloaded `weights/m5` (`facebook/wav2vec2-base`) and `weights/m7`
(`microsoft/wavlm-base-plus`) checkpoints.

## Quick start (offline synthetic smoke)

```bash
python -B -m src.models.ssl_layers --smoke --tiny --device cpu --batch-size 20 --cache cache-smoke --output out-smoke
```

## Formal run

```bash
SSL_CACHE=/path/to/MyDrive/TAME_SSL/resume-layers-v100 \
python -B -m src.models.ssl_layers --device cuda --weights /path/to/weights --data /path/to/data --output /path/to/formal_out
```

Outputs include `receipt.json` (de-identified), `metrics.csv`,
`model_differences.csv`, `cold_subset/`, and cached 13-layer utterance
representations under `resume-layers-v100/features/formal/`.
"""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def build_archives():
    embed_buf = io.BytesIO()
    with ZipFile(ARCHIVE, "w", ZIP_DEFLATED) as pkg, ZipFile(embed_buf, "w", ZIP_DEFLATED) as embed:
        for rel in SRC_FILES:
            text = Path(rel).read_text(encoding="utf-8-sig")
            pkg.writestr(f"{VERSION}/{rel}", text)
            embed.writestr(rel, text)
        pkg.writestr(f"{VERSION}/requirements.txt", REQUIREMENTS)
        pkg.writestr(f"{VERSION}/README.md", README)
    return base64.b64encode(embed_buf.getvalue()).decode("ascii")


def cell(source, markdown=False):
    content = source.strip().splitlines(True)
    if markdown:
        return {"cell_type": "markdown", "metadata": {}, "source": content}
    return {"cell_type": "code", "metadata": {}, "source": content, "outputs": [], "execution_count": None}


def build_notebook(payload):
    cells = [
        cell(
            """
# TAME Pain  /  SSL 逐层探针（L0–L12）
**`analysis-b-ssl-layers-1.0.0` · `ge4` · `seed=42` · 外 5 折内 3 折按人隔离**
定位冻结 **Wav2Vec2 (`m5`)** 与 **WavLM (`m7`)** 在 `L0–L12`（13 层，`mean+std` 1536 维）上的疼痛二分类信息峰值，并同步评估 **Nested-CV 防泄露自动选层**与**冷水内两档齐全子集（20 人 772 句）**。

- **复用既有资产**：直接复用 `MyDrive/TAME_SSL/TAME_private_v1.zip` 与 `root/weights/m5`、`root/weights/m7`，不重复下载。
- **并发提速 + 实时进度**：先一次性完成 `m5`/`m7` 的 GPU 13 层提取并落盘缓存（`root/resume-layers-v100/features/formal/`），再按 CPU 核心自动多进程并发（L4 默认 10 进程）跑完剩余探针折，每折完成实时打印进度与 ETA；缓存键与旧版 100% 兼容，无缝接续已完成折。
- **安全与隐私**：仅在确认托管计算与 Drive 持久存储均获准时选择 `hosted`；不要公开分享含输出的笔记本；仅回传脱敏 `receipt.json` 与 `layers_BA.png`。
""",
            markdown=True,
        ),
        cell(
            """
MODE = "local" #@param ["local","hosted"]
APPROVED = False #@param {type:"boolean"}
LOCAL_DIR = "" #@param {type:"string"}
import sys, os, time, tempfile, subprocess, json, hashlib, zipfile, base64, io
from pathlib import Path

if MODE == "hosted":
    if not APPROVED:
        raise RuntimeError("请先确认有权在 Colab 和 Drive 处理及保存受限数据")
    from google.colab import drive
    drive.mount("/content/drive")
    root = Path("/content/drive/MyDrive/TAME_SSL")
else:
    if Path("/content").is_dir() and "COLAB_RELEASE_TAG" in os.environ:
        raise RuntimeError("托管环境请先核对授权并选择 hosted")
    root = Path(LOCAL_DIR).expanduser() if LOCAL_DIR else Path.home() / "TAME_SSL"

def sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

bundle = root / "TAME_private_v1.zip"
EXPECTED_BUNDLE = "571c44fb28c2c0c6fce08c1f0c601cfa89e6deb033ba6da17c9e1f7e12b83304"
if not bundle.is_file():
    raise FileNotFoundError(f"未找到输入包: {bundle}")
if sha256_file(bundle) != EXPECTED_BUNDLE:
    raise ValueError("TAME_private_v1.zip SHA-256 校验失败")

EXPECTED_WEIGHTS = {
    "m5": {
        "pytorch_model.bin": "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21",
        "config.json": "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
    },
    "m7": {
        "pytorch_model.bin": "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
        "config.json": "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4",
    },
}
for name, files_map in EXPECTED_WEIGHTS.items():
    folder = root / "weights" / name
    status = {}
    for fname, expected in files_map.items():
        p = folder / fname
        status[fname] = p.is_file() and sha256_file(p) == expected
    print(f"权重复用检查 {name}:", status)

work = Path(tempfile.mkdtemp(prefix="tame_ssl_layers_"))
data = work / "data"
with zipfile.ZipFile(bundle) as z:
    z.extractall(data)
print("输入包通过校验，WAV 数量:", len(list(data.rglob("*.wav"))))
cache_preview = root / "resume-layers-v100"
n_npz = len(list((cache_preview / "features" / "formal").glob("*.npz"))) if (cache_preview / "features" / "formal").is_dir() else 0
n_parquet = len(list((cache_preview / "probes" / "formal").rglob("*.parquet"))) if (cache_preview / "probes" / "formal").is_dir() else 0
print(f"CPU 核数: {os.cpu_count()} | 预计并发进程: {max(1, min(os.cpu_count() or 1, 10))} | 可复用缓存: features={n_npz} .npz, probes={n_parquet}/135 .parquet")
"""
        ),
        cell(
            """
# 独立依赖目录，不覆盖运行时 PyTorch
import torch
from packaging.version import Version

assert Version(torch.__version__.split("+")[0]) >= Version("2.6") and torch.cuda.is_available(), "请连接支持 CUDA 的 GPU 运行时"
print("PyTorch:", torch.__version__, "| GPU:", torch.cuda.get_device_name())

deps = work / "deps"
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps), "--only-binary=:all:",
    "transformers==4.57.3", "huggingface-hub==0.36.0", "tokenizers==0.22.1",
    "numpy==2.2.6", "scipy==1.15.3", "scikit-learn==1.7.2",
    "pandas==2.3.3", "pyarrow==20.0.0", "fsspec==2025.3.2",
])
env = dict(
    os.environ,
    PYTHONPATH=os.pathsep.join([str(work), str(deps)]),
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    USE_TF="0",
    USE_FLAX="0",
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
env.pop("SSL_CACHE", None)
"""
        ),
        cell(
            """# 内嵌源码包（analysis-b-ssl-layers-1.0.0），仅含 Python 源码
source = base64.b64decode(\""""
            + payload
            + """\")
with zipfile.ZipFile(io.BytesIO(source)) as z:
    z.extractall(work)

cache_root = root / "resume-layers-v100"

def launch(stage, *flags):
    import uuid
    dest = root / "runs" / f"layers-{stage}-{uuid.uuid4().hex[:10]}"
    settings = env.copy()
    if stage == "formal":
        settings["SSL_CACHE"] = str(cache_root)
    print("运行目录:", dest.name, flush=True)
    cmd = [
        sys.executable, "-B", "-s", "-u", "-m", "src.models.ssl_layers",
        "--device", "cuda",
        "--weights", str(root / "weights"),
        "--data", str(data),
        "--output", str(dest),
        *flags,
    ]
    if stage == "formal":
        cmd.extend(["--batch-size", "600"])
    result = subprocess.run(cmd, cwd=work, env=settings)
    result.check_returncode()
    report = json.loads((dest / "receipt.json").read_text(encoding="utf-8"))
    assert report["exit_code"] == 0 and not any(report["overlaps"].values())
    print(stage, "pids=", report["pids"], "samples=", report["samples"], "folds=", report["folds"], "overlaps=", report["overlaps"])
    return dest, report

launch("smoke", "--smoke", "--tiny", "--batch-size", "20")
launch("preflight", "--preflight")
print("环境、五折、原始 PCM 校验通过")
"""
        ),
        cell(
            """
# 正式运行：复用 weights/m5 与 weights/m7，单次前向提取 L0-L12 并持久化至 resume-layers-v100
dest, report = launch("formal")
EXPECTED_FOLD = "86c68347ddd6793c4d029cd343c267c52505d59bb401657f9ffda54f66959ca6"
assert report["fold_version"] == EXPECTED_FOLD
assert report["pcm_verified"] == 3542 and report["pids"] == 46 and report["samples"] == 3542
assert report["cold_subset"] == {"n_pids": 20, "n_rows": 772}
assert report["anchor_checks"]["m1_comb_37"]["passed"]
assert report["anchor_checks"]["l12_equals_last_hidden_state"]["passed"]

full_map = {r["model"]: r["value"] * 100 for r in report["metrics"]}
cold_map = {r["model"]: r["value"] * 100 for r in report["cold_metrics"]}

print("\\n=== 锚点核验 ===")
print(f"M1 DSP (m1_comb_37): {full_map['m1_comb_37']:.6f}% (diff={report['anchor_checks']['m1_comb_37']['abs_diff']:.2e})")
for k, info in report["anchor_checks"]["l12_vs_v101"].items():
    print(f"{k}_L12 vs v1.0.1: observed={info['observed']*100:.2f}% ref={info['reference']*100:.2f}% diff={info['abs_diff']*100:.4f}pp")

print("\\n=== L0–L12 BA 对照表（全量 46 人 / 冷水 20 人） ===")
print(f"{'Layer':<6} {'m5_Full':>9} {'m5_Cold':>9} {'m7_Full':>9} {'m7_Cold':>9}")
for i in range(13):
    L = f"L{i}"
    print(f"{L:<6} {full_map[f'm5_{L}']:>8.2f}% {cold_map[f'm5_{L}']:>8.2f}% {full_map[f'm7_{L}']:>8.2f}% {cold_map[f'm7_{L}']:>8.2f}%")

print("\\n=== Nested-CV 自动选层结果 ===")
for name in ("m5", "m7"):
    chosen = [f"fold{r['outer_fold']}:{r['selected_layer']}" for r in report["nested_layer_selection"][name]]
    print(f"{name}_nested_layer: full={full_map[f'{name}_nested_layer']:.2f}% | cold={cold_map[f'{name}_nested_layer']:.2f}% | {', '.join(chosen)}")

print("\\n表征缓存已保留在 Drive:")
for name, info in report["feature_cache"].items():
    print(f"  {cache_root / info['file']} shape={info['shape']} dtype={info['dtype']}")
"""
        ),
        cell(
            """
import matplotlib.pyplot as plt
import numpy as np

full_map = {r["model"]: r["value"] * 100 for r in report["metrics"]}
cold_map = {r["model"]: r["value"] * 100 for r in report["cold_metrics"]}
x = np.arange(13)
layer_labels = [f"L{i}" for i in x]

m5_full = [full_map[f"m5_L{i}"] for i in x]
m5_cold = [cold_map[f"m5_L{i}"] for i in x]
m7_full = [full_map[f"m7_L{i}"] for i in x]
m7_cold = [cold_map[f"m7_L{i}"] for i in x]
m1_ba = full_map["m1_comb_37"]

fig, ax = plt.subplots(figsize=(10.2, 5.4))
ax.axvspan(4, 8, color="#e8f1f8", alpha=0.85, zorder=0, label="Middle layers (L4–L8)")
ax.axhline(m1_ba, ls="--", lw=1.4, color="#67788c", label=f"M1 DSP ({m1_ba:.2f}%)")
ax.axhline(50.0, ls=":", lw=1.2, color="#ca8035", label="Chance (50.00%)")

ax.plot(x, m5_full, marker="o", lw=2.2, color="#1f6b99", label="Wav2Vec2 (m5) — All 46 PIDs")
ax.plot(x, m5_cold, marker="o", ls="--", lw=1.7, color="#68a7d0", label="Wav2Vec2 (m5) — Cold 20 PIDs")
ax.plot(x, m7_full, marker="s", lw=2.2, color="#138475", label="WavLM (m7) — All 46 PIDs")
ax.plot(x, m7_cold, marker="s", ls="--", lw=1.7, color="#65b8aa", label="WavLM (m7) — Cold 20 PIDs")

for vals, color, dy in [(m5_full, "#1f6b99", 8), (m7_full, "#138475", -14)]:
    peak = int(np.argmax(vals))
    ax.annotate(
        f"L{peak}: {vals[peak]:.2f}%",
        xy=(peak, vals[peak]),
        xytext=(0, dy),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=color,
    )

m5_nest = full_map["m5_nested_layer"]
m7_nest = full_map["m7_nested_layer"]
ax.set_xticks(x, layer_labels)
y_min = min(40.0, min(m5_full + m5_cold + m7_full + m7_cold) - 3.0)
y_max = max(68.0, max(m5_full + m5_cold + m7_full + m7_cold + [m1_ba]) + 4.0)
ax.set_ylim(y_min, y_max)
ax.set_xlabel("Hidden layer (L0 = CNN projection, L1–L12 = Transformer layers)")
ax.set_ylabel("Balanced accuracy (%)")
ax.set_title(
    "TAME Pain (NRS >= 4)  /  L0–L12 Layer Probing  /  5-fold PID-isolated\\n"
    f"Nested-CV auto layer: Wav2Vec2 {m5_nest:.2f}%  |  WavLM {m7_nest:.2f}%",
    fontsize=11,
)
ax.grid(axis="y", ls=":", alpha=0.45)
ax.legend(loc="best", fontsize=8.5, ncol=2, frameon=True)
fig.tight_layout()

plot_path = dest / "layers_BA.png"
fig.savefig(plot_path, dpi=200)
plt.show()

receipt_path = dest / "receipt.json"
print("请回传脱敏文件:", dest.name + "/receipt.json", "和", dest.name + "/layers_BA.png")
if MODE == "hosted":
    from google.colab import files
    files.download(str(receipt_path))
    time.sleep(1.5)
    files.download(str(plot_path))
"""
        ),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        },
        "cells": cells,
    }
    for idx, c in enumerate(cells[1:], start=1):
        compile("".join(c["source"]), f"cell_{idx}", "exec")
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    payload = build_archives()
    build_notebook(payload)
    for path in (ARCHIVE, NOTEBOOK):
        raw = path.read_bytes()
        print(f"{path} | {len(raw)} bytes | sha256={sha256_bytes(raw)}")


if __name__ == "__main__":
    main()
