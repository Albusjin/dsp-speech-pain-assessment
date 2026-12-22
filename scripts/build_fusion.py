"""Build a code-only release and independent private inputs, no waveform transfer."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json

name = "tame-fusion-1.0.0"
root = Path(__file__).resolve().parents[1]
dist = root/"outputs/releases"
dist.mkdir(parents=True, exist_ok=True)
files = ["src/__init__.py","src/models/__init__.py","src/models/fusion_ref.json","tests/test_fusion.py"]
files.extend("src/models/"+s+".py" for s in "fusion estimators evaluation panels folds splits synthetic cohort".split())
payload = {f:(root/f).read_bytes() for f in files}
for f in ("start.py","requirements.txt","README.md"):
    payload[f]=(root/"scripts/fusion_cpu"/f).read_bytes()
payload["files.json"]=json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in payload.items()},indent=2).encode()
with ZipFile(dist/(name+".zip"),"w",ZIP_DEFLATED) as z:
    for k,v in payload.items():
        z.writestr(name+"/"+k,v)
if not (dist/"TAME_private_v1.zip").is_file():
    print("Code archive ready. No private input bundle supplied.")
    raise SystemExit(0)
inputs = ["manifest_tame.csv","derived/tame_v1/16k_full/features.parquet","dev_pids.txt"]
with ZipFile(dist/"TAME_private_v1.zip") as orig:
    data = [orig.read(k) for k in inputs]
if [hashlib.sha256(v).hexdigest() for v in data] != json.loads(payload["src/models/fusion_ref.json"])["inputs"]:
    raise ValueError("input digest")
with ZipFile(dist/"fusion-inputs-private-v1.zip","w",ZIP_DEFLATED) as z:
    for k,v in zip(inputs,data):
        z.writestr(k,v)

template = (root/"scripts/fusion_cpu/Upload-Fusion.ps1").read_text(encoding="ascii")
for token, path in (("CODEHASH",dist/(name+".zip")),("INPUTHASH",dist/"fusion-inputs-private-v1.zip")):
    template = template.replace(token,hashlib.sha256(path.read_bytes()).hexdigest())
(dist/"Upload-Fusion.ps1").write_text(template,encoding="ascii")
