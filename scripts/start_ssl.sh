#!/usr/bin/env bash
set -euo pipefail
: "${B_PYTHON:?}" "${DATA_ROOT:?}" "${B_OUT:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$B_PYTHON" -m venv --system-site-packages .ssl-env
py=.ssl-env/bin/python
"$py" -m pip install -r requirements.txt
"$py" -B -m src.models.pretrained --preflight --data "$DATA_ROOT" --output "$B_OUT/preflight"
"$py" -B - <<'PY'
from pathlib import Path
import subprocess
from src.models.pretrained import MODELS, digest
for name, (repo, rev, weights, config) in MODELS.items():
    target = Path("weights") / name
    target.mkdir(exist_ok=True, parents=True)
    for filename, expected in [("config.json", config), ("pytorch_model.bin", weights)]:
        path = target / filename
        if path.exists() and digest(path) == expected:
            continue
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{filename}"
        part = path.with_suffix(".partial")
        subprocess.run(["curl","-fL","--retry","3","-C","-","-o",str(part),url],check=True)
        if digest(part) != expected:
            raise ValueError(f"{name} {filename} digest mismatch")
        part.replace(path)
PY
"$py" -B -m src.models.pretrained --smoke --output "$B_OUT/smoke"
"$py" -B -m src.models.pretrained --data "$DATA_ROOT" --output "$B_OUT/formal"
