"""Build the self-contained source archive for the frozen encoder experiment."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

name = "analysis-b-ssl-1.0.0"
archive = Path("outputs/releases") / (name + ".zip")
archive.parent.mkdir(parents=True, exist_ok=True)
files = ["src/__init__.py", "scripts/start_ssl.sh"]
files += [f"src/models/{module}.py" for module in (
    "__init__", "splits", "cohort", "estimators", "evaluation", "folds", "panels", "synthetic", "pretrained")]
with ZipFile(archive, "w", ZIP_DEFLATED) as package:
    for file in files:
        package.writestr(f"{name}/{file}", Path(file).read_text(encoding="utf-8-sig"))
    package.writestr(f"{name}/requirements.txt",
                     "transformers==4.57.3\nhuggingface-hub==0.36.0\ntorch>=2.6\nnumpy\npandas\nscipy\nscikit-learn\npyarrow\n")
    package.writestr(f"{name}/README.md", """# Frozen speech encoders 1.0.0

Use Python 3.12 with CUDA PyTorch >=2.6. From the extracted directory run

    export B_PYTHON=/absolute/path/to/your/python3.12
    export DATA_ROOT=/absolute/path/to/the/previous/cpu/data
    export B_OUT=/absolute/path/to/a/new/ssl/output
    CUDA_VISIBLE_DEVICES="$FREE_GPU" bash scripts/start_ssl.sh

Set FREE_GPU to an allocated GPU index. DATA_ROOT must contain manifest_tame.csv, dev_pids.txt,
derived/tame_v1/16k_full/features.parquet and raw/tame_pain/ as indexed by wav_path.
The launcher installs dependencies in a private venv using the parent Torch.
It checks PCM and folds, obtains three pinned checkpoints (~1.14 GB), then runs
synthetic inference and the frozen TAME ge4 experiment. Only return formal/receipt.json
from B_OUT. On failure return the failed stage receipt if present. Use a fresh B_OUT
for reruns. Validated checkpoints are reusable in weights/m5, m6, m7.
Offline pipeline test after installation

    python -B -m src.models.pretrained --smoke --tiny --device cpu --output tiny-test

Tiny uses random reduced models. Formal acceptance requires 46 people, 3542 samples,
five folds, no overlaps, matched M1 BA, four encoder comparisons and 2000 paired draws.
""")
print(archive)
