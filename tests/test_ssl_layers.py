"""Tests for L0-L12 SSL layer probing helpers, resume determinism, and privacy."""
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers not installed in base CPU environment")
class TestSSLLayers(unittest.TestCase):
    def test_select_comparisons_sign_flip(self):
        from src.models.ssl_layers import select_comparisons

        paired = pd.DataFrame(
            [
                {
                    "task": "ge4",
                    "metric": "balanced_accuracy",
                    "reference_model": "m5_L10",
                    "model": "m5_L12",
                    "n_pids": 46,
                    "difference": -0.02,
                    "ci_low": -0.05,
                    "ci_high": 0.01,
                    "bootstrap_valid": 2000,
                    "bootstrap_requested": 2000,
                },
                {
                    "task": "ge4",
                    "metric": "balanced_accuracy",
                    "reference_model": "m5_L12",
                    "model": "m5_L2",
                    "n_pids": 46,
                    "difference": 0.03,
                    "ci_low": -0.01,
                    "ci_high": 0.07,
                    "bootstrap_valid": 2000,
                    "bootstrap_requested": 2000,
                },
            ]
        )
        out = select_comparisons(paired, "m5_L12", ["m5_L10", "m5_L2"])
        by_model = {r["model"]: r for r in out}
        self.assertAlmostEqual(by_model["m5_L10"]["difference"], 0.02)
        self.assertAlmostEqual(by_model["m5_L10"]["ci_low"], -0.01)
        self.assertAlmostEqual(by_model["m5_L10"]["ci_high"], 0.05)
        self.assertAlmostEqual(by_model["m5_L2"]["difference"], 0.03)
        self.assertAlmostEqual(by_model["m5_L2"]["ci_low"], -0.01)
        self.assertAlmostEqual(by_model["m5_L2"]["ci_high"], 0.07)

    def test_smoke_tiny_resume_and_privacy(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_clean = root / "cache_clean"
            run_clean = root / "run_clean"
            cmd = [
                sys.executable, "-B", "-m", "src.models.ssl_layers",
                "--smoke", "--tiny", "--device", "cpu", "--batch-size", "20",
                "--cache", str(cache_clean), "--output", str(run_clean),
            ]
            subprocess.run(cmd, cwd=repo, check=True)

            # Simulate interrupted run: keep m5 summary, drop m7 summary, drop half probe folds,
            # and resume with 2 spawned workers to verify multiprocessing equivalence and cache compatibility.
            cache_resume = root / "cache_resume"
            shutil.copytree(cache_clean, cache_resume)
            for p in (cache_resume / "features" / "smoke").glob("m7_*"):
                p.unlink()
            probe_dirs_before = sorted(p.name for p in (cache_resume / "probes" / "smoke").iterdir() if p.is_dir())
            probe_files = sorted((cache_resume / "probes" / "smoke").rglob("*.parquet"))
            for p in probe_files[::2]:
                p.unlink()
                marker = p.with_suffix(".sha256")
                if marker.exists():
                    marker.unlink()

            run_resume = root / "run_resume"
            cmd_resume = [
                sys.executable, "-B", "-m", "src.models.ssl_layers",
                "--smoke", "--tiny", "--device", "cpu", "--batch-size", "20", "--workers", "2",
                "--cache", str(cache_resume), "--output", str(run_resume),
            ]
            subprocess.run(cmd_resume, cwd=repo, check=True)
            probe_dirs_after = sorted(p.name for p in (cache_resume / "probes" / "smoke").iterdir() if p.is_dir())
            self.assertEqual(probe_dirs_before, probe_dirs_after)

            # Also verify a completely fresh cold run with --workers 2 matches --workers 1 exactly.
            run_mp_cold = root / "run_mp_cold"
            cmd_mp_cold = [
                sys.executable, "-B", "-m", "src.models.ssl_layers",
                "--smoke", "--tiny", "--device", "cpu", "--batch-size", "20", "--workers", "2",
                "--cache", str(root / "cache_mp_cold"), "--output", str(run_mp_cold),
            ]
            subprocess.run(cmd_mp_cold, cwd=repo, check=True)
            pd.testing.assert_frame_equal(
                pd.read_csv(run_clean / "predictions.csv"),
                pd.read_csv(run_mp_cold / "predictions.csv"),
                atol=1e-12,
                rtol=0,
            )

            pd.testing.assert_frame_equal(
                pd.read_csv(run_clean / "predictions.csv"),
                pd.read_csv(run_resume / "predictions.csv"),
                atol=1e-12,
                rtol=0,
            )
            pd.testing.assert_frame_equal(
                pd.read_csv(run_clean / "metrics.csv"),
                pd.read_csv(run_resume / "metrics.csv"),
                atol=1e-12,
                rtol=0,
            )
            pd.testing.assert_frame_equal(
                pd.read_csv(run_clean / "cold_subset" / "metrics.csv"),
                pd.read_csv(run_resume / "cold_subset" / "metrics.csv"),
                atol=1e-12,
                rtol=0,
            )
            r1 = json.loads((run_clean / "receipt.json").read_text(encoding="utf-8"))
            r2 = json.loads((run_resume / "receipt.json").read_text(encoding="utf-8"))
            r3 = json.loads((run_mp_cold / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(r1["exit_code"], 0)
            self.assertEqual(r2["exit_code"], 0)
            self.assertEqual(r3["exit_code"], 0)
            self.assertEqual(r1["workers"], 1)
            self.assertEqual(r2["workers"], 2)
            self.assertEqual(r1["config_sha256"], r2["config_sha256"])
            self.assertEqual(r1["config_sha256"], r3["config_sha256"])
            self.assertTrue(r2["feature_cache"]["m5"]["resumed_summary"])
            self.assertFalse(r2["feature_cache"]["m7"]["resumed_summary"])
            self.assertEqual(r1["nested_layer_selection"], r2["nested_layer_selection"])
            self.assertEqual(r1["nested_layer_selection"], r3["nested_layer_selection"])
            self.assertEqual(r1["metrics"], r2["metrics"])
            self.assertEqual(r1["cold_metrics"], r2["cold_metrics"])
            self.assertEqual(r1["cold_subset"], {"n_pids": 13, "n_rows": 26})

            raw_receipt = (run_clean / "receipt.json").read_text(encoding="utf-8")
            self.assertNotIn("tame_p", raw_receipt)
            self.assertNotIn("sample_id", raw_receipt)
            self.assertNotIn(str(root), raw_receipt)


if __name__ == "__main__":
    unittest.main()
