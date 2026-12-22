"""Frozen speech encoders, identical PID folds and paired M1 reference."""
import argparse
import hashlib
import json
import platform
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

from src.models.cohort import build_cohort, read_inputs
from src.models.estimators import fit_oof
from src.models.evaluation import evaluate, recompute
from src.models.folds import audit_folds, fold_version, make_folds
from src.models.panels import PANELS
from src.models.synthetic import generate

VERSION = "analysis-b-ssl-1.0.0"
MODELS = {
    "m5": ("facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8", "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21",
           "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae"),
    "m6": ("facebook/hubert-base-ls960", "dba3bb02fda4248b6e082697eee756de8fe8aa8a", "062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad",
           "56be398848bbd9cbc720172b0d45b2f01cac7652f2968f0f31f5faf9f2986acc"),
    "m7": ("microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b", "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
           "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4"),
}
FOLD = "86c68347ddd6793c4d029cd343c267c52505d59bb401657f9ffda54f66959ca6"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(args):
    if args.smoke:
        directory = args.output / "fixture"
        generate(directory)
        manifest, features = read_inputs(directory / "manifest.csv", directory / "features.parquet")
        dev = (directory / "dev_pids.txt").read_text().split()
    else:
        paths = [args.data / "manifest_tame.csv", args.data / "derived/tame_v1/16k_full/features.parquet",
                 args.data / "dev_pids.txt"]
        expected = ["8627e8522d42b27b85a17112f66c1c779269ac270a8818798ce65797b5186495",
                    "4498f8dc379091a8476dc7da561e1a6c0c067612d93e9aa5551fa2322730bd68",
                    "3d7df9dd6d65717336cffefda462ed38b3385a3cad8a6582037c20ab9418c65b"]
        check([digest(p) for p in paths] == expected, "input digest")
        manifest, features = read_inputs(*paths[:2])
        dev = paths[2].read_text(encoding="utf-8-sig").split()
    rows, _ = build_cohort(manifest, features, "16k_full", "ge4")
    if args.smoke:
        rows = rows.groupby(["pid", "target"]).head(1).copy()
        rows["wav_path"] = rows.sample_id + ".wav"
        for index, row in rows.iterrows():
            time = np.arange(6400 + index) / 16000
            pcm = (10000 * np.sin(2*np.pi*(150 + index)*time)).astype("<i2").tobytes()
            with wave.open(str(directory / row.wav_path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(pcm)
            rows.loc[index, "pcm_hash"] = hashlib.sha1(pcm).hexdigest()
    rows, folds = make_folds(rows, dev, (0, 1), 42)
    if not args.smoke:
        check(fold_version(folds) == FOLD and len(rows) == 3542, "frozen cohort")
    return rows, folds


def waveform(path, expected):
    with wave.open(str(path), "rb") as wav:
        check(wav.getparams()[:3] == (1, 2, 16000), "audio format")
        pcm = wav.readframes(wav.getnframes())
    check(hashlib.sha1(pcm).hexdigest() == expected, "PCM mismatch")
    signal = torch.tensor(np.frombuffer(pcm, dtype="<i2"), dtype=torch.float32) / 32768
    return (signal - signal.mean()) / torch.sqrt(signal.var(unbiased=False) + 1e-7)


def load_encoder(folder, name):
    _, _, weights, config = MODELS[name]
    check(digest(folder / "config.json") == config and digest(folder / "pytorch_model.bin") == weights,
          "checkpoint fingerprint")
    encoder, info = transformers.AutoModel.from_pretrained(
        folder, local_files_only=True, output_loading_info=True, weights_only=True)
    check(not info["missing_keys"] and not info["mismatched_keys"], "incomplete encoder")
    return encoder


@torch.inference_mode()
def extract(rows, name, args):
    if args.tiny:
        classes = {"m5": transformers.Wav2Vec2Config, "m6": transformers.HubertConfig,
                   "m7": transformers.WavLMConfig}
        tiny = classes[name](hidden_size=32, num_attention_heads=2, num_hidden_layers=2,
                             intermediate_size=64, conv_dim=(16,)*7, num_conv_pos_embedding_groups=2)
        encoder = transformers.AutoModel.from_config(tiny)
    else:
        encoder = load_encoder(args.weights / name, name)

    encoder.eval().requires_grad_(False).to(args.device)
    vectors = []
    root = args.output / "fixture" if args.smoke else args.data
    for i, row in enumerate(rows.itertuples()):
        signal = waveform(root / row.wav_path, row.pcm_hash)
        hidden = encoder(signal[None].to(args.device)).last_hidden_state[0]
        pooled = torch.cat([hidden.mean(0), hidden.std(0, unbiased=False)])
        vectors.append(pooled.cpu().numpy())
        if i % 250 == 0:
            print(name, i + 1, "/", len(rows), flush=True)
    matrix = np.stack(vectors)
    check(matrix.shape == (len(rows), 64 if args.tiny else 1536) and np.isfinite(matrix).all(), "invalid features")
    return pd.DataFrame(matrix, columns=[f"{name}_{i}" for i in range(matrix.shape[1])])


def run(args, receipt):
    torch.manual_seed(42)
    rows, folds = prepare(args)
    audit = audit_folds(rows, folds, (0, 1))
    audit.to_csv(args.output / "audit.csv", index=False)
    folds.to_csv(args.output / "folds.csv", index=False)
    receipt.update(fold_version=fold_version(folds), pids=rows.pid.nunique(), samples=len(rows),
                   folds=folds.outer_fold.nunique(), overlaps=audit.filter(like="overlap").sum().to_dict())
    check(receipt["folds"] == 5 and not any(receipt["overlaps"].values()), "fold audit")
    if args.preflight:
        for row in rows.itertuples():
            waveform(args.data / row.wav_path, row.pcm_hash)
        return
    choices = []
    def predict(table, panels):
        return fit_oof(table, folds, (0, 1), "ge4", 42, {key: key for key in panels},
                       output=choices, feature_panels=panels)

    reference = predict(rows, {"m1_comb_37": PANELS["comb_37"]})
    predictions = [reference]
    for name in MODELS:
        receipt["step"] = name
        vectors = extract(rows, name, args)
        panels = {"m1_" + name: list(vectors)}
        if name == "m7":
            panels["m1_m8"] = list(vectors) + list(PANELS["comb_37"])
        result = predict(pd.concat([rows, vectors], axis=1), panels)
        result["model"] = result.model.str.removeprefix("m1_")
        predictions.append(result)
        result.to_csv(args.output / f"{name}.csv", index=False)
    receipt["step"] = "recompute"
    path = args.output / "predictions.csv"
    combined = pd.concat(predictions, ignore_index=True)
    first, differences = evaluate(combined)
    combined.to_csv(path, index=False)
    second = recompute(path, args.output)
    pd.testing.assert_frame_equal(first, second, check_dtype=False)
    paired = pd.read_csv(args.output / "model_differences.csv")
    pd.testing.assert_frame_equal(differences, paired, check_dtype=False, atol=1e-12, rtol=0)
    if not args.smoke:
        check(abs(second.loc[second.model.eq("m1_comb_37"), "value"].item()-0.5933532670921633)<1e-12,
              "M1 mismatch")
    check(len(paired) == 10 and paired.bootstrap_valid.eq(2000).all(), "unpaired results")
    pd.DataFrame(choices).to_csv(args.output / "parameters.csv", index=False)
    receipt.update(metrics=second.to_dict("records"), differences=paired.to_dict("records"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--preflight", action="store_true")
    parser.add_argument("--tiny", action="store_true", help="random reduced encoders for smoke only")
    args = parser.parse_args()
    if args.tiny and not args.smoke:
        parser.error("--tiny requires --smoke")
    if not args.smoke and not args.data:
        parser.error("--data is required")
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(tiny=args.tiny, models=MODELS, seed=42, pooling="last_mean_std", task="ge4", fusion="m7+comb_37")
    receipt = dict(package=VERSION, config=config, device=args.device, torch=torch.__version__,
                   python=platform.python_version(), transformers=transformers.__version__,
                   stage="smoke" if args.smoke else "preflight" if args.preflight else "formal",
                   input_version="synthetic-b-v1" if args.smoke else "tame-frozen-v1",
                   config_sha256=hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                   step="inputs", exit_code=1)
    try:
        run(args, receipt)
        receipt.update(exit_code=0, step="complete")
    except Exception as error:
        receipt["error_type"] = type(error).__name__
        raise
    finally:
        receipt["artifacts"] = {p.name: digest(p) for p in args.output.glob("*.csv")}
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
