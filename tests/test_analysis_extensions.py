"""Verify independent statistical units and the ablation/external guards."""

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.analysis.within_subject import PRIMARY, aggregate, paired_condition, rating_slope
from src.models.ablations import align, calibrate
from src.models.cohort import build_cohort, read_inputs
from src.models.external import low_alarm
from src.models.panels import PANELS
from src.models.run import selected_models
from src.models.synthetic import generate


class AnalysisExtensions(unittest.TestCase):
    def test_main_panel_excludes_only_perturbation_and_scopes_sensitivity(self):
        reduced, original = PANELS["comb_37"], PANELS["comb_39"]
        self.assertEqual(len(PANELS["core_11"]), 11)
        self.assertEqual(len(reduced), 37)
        self.assertEqual(set(original) - set(reduced), {"jitter_local", "shimmer_local"})
        self.assertIn("alpha_ratio_db", reduced)
        models = selected_models("cpu-xgb", "core_11")
        self.assertEqual(models["m2_rf"], "comb_37")
        self.assertEqual(models["m2_xgb"], "comb_37")
        self.assertNotIn("m1_comb_39", models)
        self.assertEqual(selected_models("cpu-xgb", "core_11", True), models | {"m1_comb_39": "comb_39"})
        with self.assertRaisesRegex(ValueError, "requires core_11"):
            selected_models("cpu", "core_13", True)

    def test_repeated_sentences_reduce_to_batches_and_people(self):
        data = pd.DataFrame([
            ("tame_a", "L", "warm", "1", 1, 1),
            ("tame_a", "L", "warm", "1", 1, 3),
            ("tame_a", "L", "cold", "2", 4, 5),
            ("tame_a", "R", "warm", "3", 1, 1),
            ("tame_a", "R", "cold", "4", 4, 2),
            ("tame_b", "L", "warm", "5", 1, 3),
            ("tame_b", "L", "cold", "6", 4, 3),
        ], columns=["pid", "hand", "condition", "rating_block_id", "score", PRIMARY[0]])
        batches = aggregate(data, PRIMARY[:1])
        self.assertEqual(len(batches), 6)
        result, persons = paired_condition(batches, PRIMARY[0], 42, 2000)
        self.assertEqual(persons.difference.tolist(), [2, 0])
        self.assertEqual((result["n_pids"], result["n_zero"], result["n_single_hand"]), (2, 1, 1))
        self.assertEqual((result["median"], result["p"]), (1, 1))
        slope = rating_slope(batches, PRIMARY[0], 42, 25)
        self.assertEqual(slope["same_condition_pids"], 0)
        self.assertTrue(np.isnan(slope["slope"]))

    def test_calibration_excludes_entire_shared_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "inputs"
            generate(root, extended=True)
            manifest, features = read_inputs(root / "manifest.csv", root / "features.parquet")
            rows, _ = build_cohort(manifest, features, task="ge4")
            raw, relative, anchors = calibrate(rows, PANELS["comb_39"])
            self.assertEqual(len(anchors), 60)
            self.assertEqual(len(raw), 360)
            self.assertEqual(len(relative), 360)
            self.assertFalse(set(raw.rating_source_id) & set(anchors.rating_source_id))
            self.assertFalse(set(raw.rating_block_id) & set(anchors.rating_block_id))
            self.assertFalse(relative.f0_st_median.equals(raw.f0_st_median))
            self.assertEqual(raw.target.tolist(), relative.target.tolist())
            altered = raw.copy()
            altered.iloc[0, altered.columns.get_loc("pcm_hash")] = "changed"
            with self.assertRaisesRegex(ValueError, "inconsistent sample"):
                align({"original": raw, "other": altered})

    def test_relaxed_calibration_selects_unflagged_warm_low_batches(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "inputs"
            generate(root, extended=True)
            manifest, features = read_inputs(root / "manifest.csv", root / "features.parquet")
            rows, _ = build_cohort(manifest, features, task="ge4")
            order = rows.groupby("pid").cumcount() + 1
            rows = rows.assign(calibration_role="none", trial_order=order)
            with self.assertRaisesRegex(ValueError, "no target samples"):
                calibrate(rows, PANELS["comb_37"], "zero")
            raw, relative, anchors = calibrate(rows, PANELS["comb_37"], "low")
            chosen = rows.loc[rows.sample_id.isin(anchors.sample_id)]
            self.assertTrue(chosen.condition.eq("warm").all())
            self.assertTrue(chosen.score.between(1, 3).all())
            self.assertTrue(anchors.groupby("pid").size().eq(2).all())
            self.assertEqual(raw.sample_id.tolist(), relative.sample_id.tolist())
            self.assertFalse(set(raw.rating_source_id) & set(anchors.rating_source_id))
            self.assertFalse(set(raw.rating_block_id) & set(anchors.rating_block_id))

    def test_low_score_alarm_weights_people_equally(self):
        rows = pd.DataFrame({"pid": ["a", "a", "a", "b"], "y_true": [0, 0, 0, 0],
                             "y_pred": [0, 0, 1, 1]})
        result = low_alarm(rows, 42)
        self.assertAlmostEqual(result["fpr"], 2 / 3)
        self.assertAlmostEqual(result["specificity"], 1 / 3)
        self.assertTrue(np.isnan(result["sensitivity"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch unavailable")
    def test_logmel_index_and_padding(self):
        import torch
        from src.models.logmel import read_logmel, verify_padding

        torch.set_num_threads(1)
        verify_padding(torch.device("cpu"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            rows = pd.DataFrame({"sample_id": ["s01"], "pid": ["tame_p01"], "variant_id": ["16k_full"]})
            index = rows.assign(frames=21, extractor_version="test", config_hash="frozen")
            index.to_csv(path / "index.csv", index=False)
            np.savez(path / "logmel.npz", s01=np.ones((64, 21), dtype=np.float32))
            arrays, metadata = read_logmel(rows, path / "index.csv", path / "logmel.npz")
            self.assertEqual(arrays[0].shape, (64, 21))
            self.assertEqual(metadata["config_hash"], "frozen")
            index.assign(frames=20).to_csv(path / "index.csv", index=False)
            with self.assertRaisesRegex(ValueError, "indexed frames"):
                read_logmel(rows, path / "index.csv", path / "logmel.npz")


    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch unavailable")
    def test_native_logmel_preserves_row_order_and_checks_joined_frames(self):
        from src.models.logmel import read_logmel_by_pid

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder) / "16k_full" / "log_mel_by_pid"
            directory.mkdir(parents=True)
            rows = pd.DataFrame({
                "sample_id": ["b", "a"], "pid": ["tame_p02", "tame_p01"],
                "variant_id": "16k_full", "valid_frames": [20, 21],
                "extractor_version": "dsp_handcrafted_v1", "config_hash": "test-config",
            })
            np.savez(directory / "tame_p01.npz", a=np.ones((64, 21)), excluded=np.empty((64, 0)))
            np.savez(directory / "tame_p02.npz", b=np.ones((64, 20)))
            arrays, log = read_logmel_by_pid(rows, directory)
            self.assertEqual([x.shape for x in arrays], [(64, 20), (64, 21)])
            self.assertEqual(log["archives"], 2)
            self.assertEqual(len(log["cache_sha256"]), 64)
            self.assertEqual(log, read_logmel_by_pid(rows.iloc[::-1], directory)[1])
            with self.assertRaisesRegex(ValueError, "valid_frames"):
                read_logmel_by_pid(rows.assign(valid_frames=20), directory)
            with self.assertRaisesRegex(ValueError, "lacks a joined sample_id"):
                read_logmel_by_pid(rows.assign(sample_id=["different", "a"]), directory)


    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch unavailable")
    def test_native_logmel_index_binds_exact_artifacts(self):
        from src.models.logmel import read_logmel_by_pid

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            variant = root / "16k_full"
            directory = variant / "log_mel_by_pid"
            directory.mkdir(parents=True)
            path = directory / "tame_p01.npz"
            table = variant / "features.parquet"
            index_path = variant / "log_mel_index.json"
            rows = pd.DataFrame({
                "sample_id": ["a", "b"], "pid": "tame_p01", "variant_id": "16k_full",
                "valid_frames": [20, 21], "extractor_version": "dsp_handcrafted_v1",
                "config_hash": "test-config",
            })
            rows.to_parquet(table, index=False)
            np.savez(path, a=np.ones((64, 20), dtype=np.float32), b=np.zeros((64, 21), dtype=np.float32))
            index = {
                "variant_id": "16k_full", "extractor_version": "dsp_handcrafted_v1",
                "config_hash": "test-config",
                "features_parquet_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
                "total_samples": 2, "total_npz_files": 1,
                "npz_files": {"tame_p01": {"rel_path": "log_mel_by_pid/tame_p01.npz",
                                         "size_bytes": path.stat().st_size, "num_samples": 2,
                                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}},
                "samples": {key: {"pid": "tame_p01", "npz_file": "log_mel_by_pid/tame_p01.npz",
                                  "dtype": "float32", "n_mels": 64, "n_frames": frames}
                            for key, frames in (("a", 20), ("b", 21))},
            }
            with self.assertRaisesRegex(ValueError, "missing producer log_mel_index"):
                read_logmel_by_pid(rows.iloc[:1], directory, root)
            index_path.write_text(json.dumps(index), encoding="utf8")
            samples, metadata = read_logmel_by_pid(rows.iloc[:1], directory, root)
            self.assertEqual(samples[0].shape, (64, 20))
            self.assertEqual(metadata["indexed_samples"], 2)
            self.assertEqual(metadata["features_parquet_sha256"], index["features_parquet_sha256"])
            index["samples"]["b"]["n_frames"] = 23
            index_path.write_text(json.dumps(index), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "frame count mismatch"):
                read_logmel_by_pid(rows.iloc[:1], directory, root)
            index["samples"]["b"]["n_frames"] = 21
            index_path.write_text(json.dumps(index), encoding="utf8")
            np.savez(path, a=np.zeros((64, 20), dtype=np.float32), b=np.zeros((64, 21), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "archive checksum"):
                read_logmel_by_pid(rows.iloc[:1], directory, root)
            rows.assign(extra_column=1).to_parquet(table, index=False)
            with self.assertRaisesRegex(ValueError, "features_parquet_sha256"):
                read_logmel_by_pid(rows.iloc[:1], directory, root)
