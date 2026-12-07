"""项目骨架核心模块单元测试：DSP 预处理算子、manifest 契约与防泄露划分器。"""

import unittest

import numpy as np

from src.dataset.schema import (
    map_pain_score_to_4class,
    map_pain_score_to_binary,
    validate_manifest_records,
)
from src.dsp_core.preprocessing import (
    apply_window,
    frame_signal,
    pre_emphasis,
    remove_dc_and_normalize,
    short_time_energy,
    zero_crossing_rate,
)
from src.models.splits import leave_one_subject_out, subject_group_kfold


class TestDspPreprocessing(unittest.TestCase):
    """验证 DSP 预处理算子的数学性质与张量形状。"""

    def test_remove_dc_and_normalize(self) -> None:
        sr = 16000
        t = np.arange(sr) / sr
        raw = 2.5 + 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
        normed = remove_dc_and_normalize(raw)
        self.assertAlmostEqual(float(np.mean(normed)), 0.0, places=6)
        self.assertAlmostEqual(float(np.max(np.abs(normed))), 1.0, places=6)

    def test_pre_emphasis_and_framing(self) -> None:
        sr = 16000
        t = np.arange(8000) / sr  # 0.5 秒
        low = np.sin(2.0 * np.pi * 100.0 * t)
        high = np.sin(2.0 * np.pi * 4000.0 * t)

        emph_low = pre_emphasis(low, coeff=0.97)
        emph_high = pre_emphasis(high, coeff=0.97)
        # 预加重应相对提升高频信号能量
        self.assertGreater(float(np.mean(emph_high ** 2)), float(np.mean(emph_low ** 2)))

        frames = frame_signal(emph_high, sr=sr, frame_ms=25.0, hop_ms=10.0)
        self.assertEqual(frames.ndim, 2)
        self.assertEqual(frames.shape[1], 400)

        win_frames = apply_window(frames, window_type="hamming")
        self.assertEqual(win_frames.shape, frames.shape)

    def test_energy_and_zcr_properties(self) -> None:
        sr = 16000
        t = np.arange(1600) / sr  # 0.1 秒
        silence = np.zeros_like(t)
        low_sine = np.sin(2.0 * np.pi * 200.0 * t)
        high_sine = np.sin(2.0 * np.pi * 3200.0 * t)

        sil_frames = frame_signal(silence, sr=sr, frame_ms=25.0, hop_ms=10.0)
        low_frames = frame_signal(low_sine, sr=sr, frame_ms=25.0, hop_ms=10.0)
        high_frames = frame_signal(high_sine, sr=sr, frame_ms=25.0, hop_ms=10.0)

        self.assertTrue(np.allclose(short_time_energy(sil_frames), 0.0))
        self.assertGreater(
            float(np.mean(zero_crossing_rate(high_frames))),
            float(np.mean(zero_crossing_rate(low_frames))),
        )


class TestSchemaAndSplits(unittest.TestCase):
    """验证 manifest 契约校验与防受试者泄露交叉验证。"""

    def test_pain_label_mapping(self) -> None:
        self.assertEqual(map_pain_score_to_4class(0.0), 0)
        self.assertEqual(map_pain_score_to_4class(2.0), 1)
        self.assertEqual(map_pain_score_to_4class(5.0), 2)
        self.assertEqual(map_pain_score_to_4class(9.0), 3)
        self.assertEqual(map_pain_score_to_binary(0.0), 0)
        self.assertEqual(map_pain_score_to_binary(2.0), 1)

    def test_manifest_validation(self) -> None:
        valid_records = [
            {
                "sample_id": "tame_p01_0001",
                "dataset": "tame_pain",
                "pid": "p01",
                "wav_path": "data/sample/p01_0001.wav",
                "sr": 16000,
                "duration_sec": 3.0,
                "condition": "warm",
                "pain_score": 0.0,
                "pain_class_4": 0,
                "pain_binary": 0,
                "quality_ok": True,
            },
            {
                "sample_id": "tame_p02_0001",
                "dataset": "tame_pain",
                "pid": "p02",
                "wav_path": "data/sample/p02_0001.wav",
                "sr": 16000,
                "duration_sec": 2.5,
                "condition": "cold",
                "pain_score": 5.0,
                "pain_class_4": 2,
                "pain_binary": 1,
                "quality_ok": True,
            },
        ]
        validate_manifest_records(valid_records)

        bad_record = dict(valid_records[0])
        bad_record["pain_class_4"] = 3
        with self.assertRaises(ValueError):
            validate_manifest_records([bad_record])

    def test_subject_splits_no_leakage(self) -> None:
        pids = [f"p{i:02d}" for i in range(10) for _ in range(4)]
        kfold = subject_group_kfold(pids, n_splits=5, seed=42)
        self.assertEqual(len(kfold), 5)

        seen_val: list[int] = []
        for train_idx, val_idx in kfold:
            train_pids = {pids[i] for i in train_idx}
            val_pids = {pids[i] for i in val_idx}
            self.assertEqual(len(train_pids & val_pids), 0)
            self.assertEqual(len(set(train_idx) & set(val_idx)), 0)
            seen_val.extend(val_idx)
        self.assertEqual(sorted(seen_val), list(range(len(pids))))

        loso = leave_one_subject_out(pids)
        self.assertEqual(len(loso), 10)
        for train_idx, val_idx in loso:
            train_pids = {pids[i] for i in train_idx}
            val_pids = {pids[i] for i in val_idx}
            self.assertEqual(len(train_pids & val_pids), 0)
            self.assertEqual(len(val_pids), 1)


if __name__ == "__main__":
    unittest.main()
