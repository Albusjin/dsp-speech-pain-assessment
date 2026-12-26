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


if __name__ == "__main__":
    unittest.main()
