# -*- coding: utf-8 -*-
"""Synthetic unit tests for Chinese controlled segmentation & prompt-fold partition (no restricted data required)."""
from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from scripts.bonus_exp1_prompt_dual_holdout import make_prompt_folds
from scripts.eval_zh_controlled import has_6plus6_split, smart_segment


class TestZhAndBonusHelpers(unittest.TestCase):
    def test_make_prompt_folds_zero_overlap_and_balanced(self) -> None:
        prompts = pd.Series([f"P{i:03d}" for i in range(50) for _ in range((i % 5) + 1)])
        mapping = make_prompt_folds(prompts, n_splits=5, seed=42)
        self.assertEqual(len(mapping), 50)
        folds = [set() for _ in range(5)]
        for pid_str, f in mapping.items():
            self.assertIn(f, range(5))
            folds[f].add(pid_str)
        for i in range(5):
            for j in range(i + 1, 5):
                self.assertEqual(len(folds[i] & folds[j]), 0)

    def test_synthetic_6plus6_segmentation(self) -> None:
        sr = 16000
        total_s = 50.0
        rng = np.random.default_rng(42)
        sig = (rng.normal(0.0, 1e-4, int(total_s * sr))).astype(np.float32)
        t_axis = np.arange(len(sig)) / sr
        # Place 6 segments before a 5.0s mid-recording gap, and 6 segments after
        starts = [4.0, 6.2, 8.4, 10.6, 12.8, 15.0, 21.5, 23.7, 25.9, 28.1, 30.3, 32.5]
        for st in starts:
            a, b = int(st * sr), int((st + 1.1) * sr)
            sig[a:b] += (0.25 * np.sin(2 * np.pi * 160.0 * t_axis[a:b])).astype(np.float32)

        segs, _, _, _ = smart_segment(sig, sr, min_start_s=3.5)
        ok, mid_gap = has_6plus6_split(segs, sr)
        self.assertTrue(ok)
        self.assertEqual(len(segs), 12)
        self.assertGreater(mid_gap, 4.5)

    def test_paired_sb_fit_reduces_to_paired_fit_and_shrinks_between_drift(self) -> None:
        from src.models.fusion_paired import paired_fit, paired_sb_fit

        rng = np.random.default_rng(7)
        pids = np.repeat([f"p{i}" for i in range(6)], 10)
        y = np.tile([0, 1], 30)
        # Feature 0 carries true within-speaker signal; Feature 1 carries pure speaker offset + weak signal
        spk_offset = np.repeat(rng.normal(0, 5.0, 6), 10)
        x = np.column_stack([
            y * 0.8 + rng.normal(0, 0.3, 60),
            spk_offset + y * 0.2 + rng.normal(0, 0.1, 60),
        ])
        z = np.array([[0.0, 10.0], [1.0, 10.0], [0.0, -10.0], [1.0, -10.0]])
        s0 = paired_fit(x, y, pids, z)
        s_sb0 = paired_sb_fit(x, y, pids, z, lam_b=0.0, lam=1.0)
        np.testing.assert_allclose(s0, s_sb0, rtol=1e-10, atol=1e-10)
        s_sb10 = paired_sb_fit(x, y, pids, z, lam_b=10.0, lam=1.0)
        # Between-speaker drift |score(z[0]) - score(z[2])| must shrink sharply with lam_b > 0
        self.assertLess(abs(s_sb10[0] - s_sb10[2]), abs(s0[0] - s0[2]))


if __name__ == "__main__":
    unittest.main()
