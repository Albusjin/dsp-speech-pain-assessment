"""Read-only frozen TAME audio and resumable, label-free acoustic blocks."""
import hashlib
import io
import json
import wave
import zipfile
from pathlib import Path

import numpy as np

from src.dsp_core.preprocessing import apply_lowpass_3500hz
from src.models.fusion import (INPUTS, audit_folds, build_cohort, fold_version, make_folds,
                               read_inputs, require, sha)

BUNDLE = "571c44fb28c2c0c6fce08c1f0c601cfa89e6deb033ba6da17c9e1f7e12b83304"
MODELS = {
    "m5": ("facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
           {"config.json": "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
            "pytorch_model.bin": "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21"}),
    "emotion": ("audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
                "6eba34a2485ea31cb03600241787c3a5edab8626",
                {"config.json": "c0962c3d1f065972bbebbba0bbffb8016ef4e9aae4a9b07e5fec22f770d2cddb",
                 "model.safetensors": "efa5ac1a13b2d2f42182738e44794b1eb4c0cdd221a8b4ae11304c3a5f5fae95"})
}


def cohort(bundle, out):
    require(sha(bundle) == BUNDLE, "audio bundle")
    ref = json.loads(Path(__file__).with_name("fusion_ref.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(bundle) as z:
        for name, h in zip(INPUTS, ref["inputs"]):
            path = out/name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(z.read(name))
            require(sha(path) == h, "table hash")
    raw = read_inputs(out/INPUTS[0], out/INPUTS[1])
    data, _ = build_cohort(*raw, "16k_full", "ge4")
    dev = (out/INPUTS[2]).read_text(encoding="utf-8-sig").split()
    rows, folds = make_folds(data, dev, (0, 1), 42)
    audit = audit_folds(rows, folds, (0, 1))
    require(not audit.filter(like="overlap").to_numpy().any(), "overlap")
    require((len(rows), rows.pid.nunique(), rows.sample_id.nunique(), fold_version(folds))
            == (3542, 46, 3542, ref["fold"]), "frozen cohort")
    return rows.reset_index(drop=True), folds


def audio(z, row):
    with wave.open(io.BytesIO(z.read(row.wav_path)), "rb") as wav:
        require(wav.getparams()[:3] == (1, 2, 16000), "PCM format")
        pcm = wav.readframes(wav.getnframes())
    require(hashlib.sha1(pcm).hexdigest() == row.pcm_hash, "PCM hash")
    return np.frombuffer(pcm, dtype="<i2").astype("f4") / 32768


def load(key, folder, device):
    import torch
    from transformers import Wav2Vec2Model
    for name, h in MODELS[key][2].items():
        require(sha(folder/name) == h, key+" weights")
    model, info = Wav2Vec2Model.from_pretrained(
        folder, local_files_only=True, weights_only=True, output_loading_info=True)
    require(not info["missing_keys"] and not info["mismatched_keys"], "missing encoder tensors")
    model.eval().requires_grad_(False).to(device)
    head = None
    if key == "m5":
        require(not model.config.do_stable_layer_norm, "L0 norm")
        # The input of the first encoder block is precisely hidden_states[0].
        with torch.inference_mode():
            x = torch.sin(torch.arange(8000, device=device)*.05)[None]
            ref = model(x, output_hidden_states=True).hidden_states[0]
            model.encoder.layers = torch.nn.ModuleList()
            torch.testing.assert_close(model(x).last_hidden_state, ref)
    else:
        from safetensors.torch import load_file
        state = load_file(folder/"model.safetensors")
        head = {k: state["classifier."+k].to(device)
                for k in ("dense.weight", "dense.bias", "out_proj.weight", "out_proj.bias")}
    return model, head


def neural(signal, model, head, device):
    import torch
    import torch.nn.functional as F
    def hidden(x):
        t = torch.as_tensor(x, dtype=torch.float32, device=device)
        t = (t-t.mean()) / torch.sqrt(t.var(unbiased=False)+1e-7)
        return model(t[None]).last_hidden_state[0]

    def pool(x):
        return torch.cat([x.mean(0), x.std(0, unbiased=False)])

    with torch.inference_mode():
        h = hidden(signal)
        if head is not None:
            avg = h.mean(0)
            u = F.linear(avg, head["dense.weight"], head["dense.bias"]).tanh()
            adv = F.linear(u, head["out_proj.weight"], head["out_proj.bias"])
            result = dict(emo=avg, adv=adv)
        else:
            half = len(h)//2
            require(half > 0, "short L0")
            gap = h[-half:].mean(0)-h[:half].mean(0)
            peak = torch.quantile(h, .9, dim=0)-h.mean(0)
            result = dict(ssl=pool(h), delta=gap, peak=peak,
                          lp=pool(hidden(apply_lowpass_3500hz(signal, 16000))))
        return {k: v.cpu().numpy() for k, v in result.items()}


def extract(key, rows, bundle, weights, dest, device):
    import torch
    import transformers
    dest.mkdir(exist_ok=True, parents=True)
    signature = json.dumps([BUNDLE, MODELS[key], sha(Path(__file__)), str(torch.__version__),
                            transformers.__version__, device], sort_keys=True)
    model = None
    chunks = []
    with zipfile.ZipFile(bundle) as z:
        for i in range(0, len(rows), 100):
            path = dest/f"{key}_{i:04}.npz"
            check = path.with_suffix(".sha256")
            batch = rows.iloc[i:i+100]
            ids = batch.sample_id.astype(str).tolist()
            if not (path.exists() and check.exists() and sha(path) == check.read_text()):
                if model is None:
                    model, head = load(key, weights/key, device)
                vectors = [neural(audio(z, r), model, head, device) for r in batch.itertuples()]
                values = {k: np.stack([v[k] for v in vectors]) for k in vectors[0]}
                with path.with_suffix(".tmp").open("wb") as f:
                    np.savez(f, ids=ids, signature=signature, **values)
                path.with_suffix(".tmp").replace(path)
                check.write_text(sha(path))
                print(key, i+len(batch), "/", len(rows), flush=True)
            with np.load(path, allow_pickle=False) as f:
                require(f["signature"].item() == signature and f["ids"].tolist() == ids,
                        "incompatible chunks, use a new output folder")
                chunks.append({k: f[k] for k in f.files if k not in ("ids", "signature")})
    blocks = {k: np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    dims = dict(emo=1024, adv=3) if key == "emotion" else dict(ssl=1536, lp=1536, delta=768, peak=768)
    require(set(blocks) == set(dims) and all(a.shape == (len(rows), dims[k]) and np.isfinite(a).all()
            for k, a in blocks.items()), "bad neural block")
    return blocks

