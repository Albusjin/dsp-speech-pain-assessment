"""项目骨架与 Day 1–3 冻结契约核心单元测试：DSP 预处理、manifest 契约、NaN 防护与防泄露划分器。"""

import unittest

import numpy as np

from src.dataset.schema import (
    MANIFEST_COLUMNS,
    map_pain_score_to_3class,
    map_pain_score_to_4class,
    map_pain_score_to_binary,
    parse_strict_bool,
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
from src.utils.config import compute_config_hash


def _make_full_manifest_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": "tame_fixture01.LW.1.101",
        "dataset": "tame_pain",
        "pid": "tame_fixture01",
        "wav_path": "raw/tame_pain/mic1_trim_v1/fixture01/fixture01.LW.1.101.wav",
        "sr": 16000,
        "duration_sec": 2.5,
        "language": "en",
        "condition_raw": "LW",
        "condition": "warm",
        "hand": "L",
        "session_id": "tame_fixture01_LW",
        "trial_order": 1,
        "utt_num": 1,
        "prompt_id": "101",
        "task_type": "sentence",
        "rep": 1,
        "recording_id": "fixture01.LW.1.101",
        "pcm_hash": "0123456789abcdef0123456789abcdef01234567",
        "pain_score_raw": 0.0,
        "pain_score": 1.0,
        "pain_binary_ge4": 0,
        "pain_class_3": 0,
        "pain_binary_any": None,
        "pain_class_4": None,
        "rating_block_id": "tame_fixture01_LW_b01",
        "rating_source_id": "tame_fixture01.LW.6.99999",
        "rating_source": "direct_block",
        "action_label": 0,
        "quality_ok": True,
        "exclusion_reason": "",
        "calibration_role": "warm_zero_candidate",
        "external_disturbance": False,
        "speech_error": False,
        "audio_cutout": False,
        "audible_breath": False,
        "rating_copied": False,
        "no_assigned_sentence": False,
        "no_pain_rating": False,
        "gender_reported": "Woman",
        "age_years": 21.0,
        "condition_completed": "1",
        "noise_relation": "",
        "device_id": "tame_mic1",
    }
    row.update(overrides)
    return row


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
        t = np.arange(8000) / sr
        low = np.sin(2.0 * np.pi * 100.0 * t)
        high = np.sin(2.0 * np.pi * 4000.0 * t)

        emph_low = pre_emphasis(low, coeff=0.97)
        emph_high = pre_emphasis(high, coeff=0.97)
        self.assertGreater(float(np.mean(emph_high ** 2)), float(np.mean(emph_low ** 2)))

        frames = frame_signal(emph_high, sr=sr, frame_ms=25.0, hop_ms=10.0)
        self.assertEqual(frames.ndim, 2)
        self.assertEqual(frames.shape[1], 400)

        win_frames = apply_window(frames, window_type="hamming")
        self.assertEqual(win_frames.shape, frames.shape)

    def test_energy_and_zcr_properties(self) -> None:
        sr = 16000
        t = np.arange(1600) / sr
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
    """验证 Day 1–3 冻结 manifest 契约、NaN/单类回归防护与防受试者泄露交叉验证。"""

    def test_pain_label_mapping_and_nan_safety(self) -> None:
        # 主二分类默认切点 >= 4.0，TAME 1..10 不会坍缩为单类
        tame_labels = {map_pain_score_to_binary(float(s)) for s in range(1, 11)}
        self.assertEqual(tame_labels, {0, 1})
        self.assertEqual(map_pain_score_to_binary(3.0), 0)
        self.assertEqual(map_pain_score_to_binary(4.0), 1)

        # 三分类 0-3 / 4-6 / 7-10
        self.assertEqual(map_pain_score_to_3class(1.0), 0)
        self.assertEqual(map_pain_score_to_3class(3.0), 0)
        self.assertEqual(map_pain_score_to_3class(4.0), 1)
        self.assertEqual(map_pain_score_to_3class(6.0), 1)
        self.assertEqual(map_pain_score_to_3class(7.0), 2)
        self.assertEqual(map_pain_score_to_3class(10.0), 2)

        # 四分类
        self.assertEqual(map_pain_score_to_4class(0.0), 0)
        self.assertEqual(map_pain_score_to_4class(2.0), 1)
        self.assertEqual(map_pain_score_to_4class(5.0), 2)
        self.assertEqual(map_pain_score_to_4class(9.0), 3)

        # 回归测试：NaN / None 只允许派生 None，不得静默返回 0 或 3
        self.assertIsNone(map_pain_score_to_binary(np.nan))
        self.assertIsNone(map_pain_score_to_3class(np.nan))
        self.assertIsNone(map_pain_score_to_4class(np.nan))
        self.assertIsNone(map_pain_score_to_binary(None))

        # 越界与 Inf 必须报错
        with self.assertRaises(ValueError):
            map_pain_score_to_binary(float("inf"))
        with self.assertRaises(ValueError):
            map_pain_score_to_3class(11.0)

    def test_strict_bool_parsing(self) -> None:
        self.assertFalse(parse_strict_bool("False"))
        self.assertFalse(parse_strict_bool("0"))
        self.assertTrue(parse_strict_bool("True"))
        self.assertTrue(parse_strict_bool("1"))
        with self.assertRaises(ValueError):
            parse_strict_bool("maybe")

    def test_manifest_validation_full_and_nullable(self) -> None:
        r1 = _make_full_manifest_row()
        r2 = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.7.102",
            condition_raw="LC",
            condition="cold",
            pain_score_raw=6.0,
            pain_score=6.0,
            pain_binary_ge4=1,
            pain_class_3=1,
            calibration_role="none",
        )
        # 合法无评分留痕行
        r3 = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.8.103",
            pain_score_raw=None,
            pain_score=None,
            pain_binary_ge4=None,
            pain_class_3=None,
            rating_source="missing",
            rating_source_id="unknown",
            no_pain_rating=True,
            exclusion_reason="missing_pain_score",
            calibration_role="none",
        )
        validate_manifest_records([r1, r2, r3])
        self.assertEqual(len(MANIFEST_COLUMNS), len(r1))

        # 红线：口述报分句如果未写 exclusion_reason 必须拦截
        bad_99999 = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.6.99999",
            prompt_id="99999",
            task_type="rating_utterance",
            exclusion_reason="",
        )
        with self.assertRaises(ValueError):
            validate_manifest_records([bad_99999])

        # 缺失评分却强填标签必须拦截
        bad_missing = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.9.104",
            pain_score=None,
            pain_binary_ge4=0,
            pain_class_3=None,
            exclusion_reason="missing_pain_score",
        )
        with self.assertRaises(ValueError):
            validate_manifest_records([bad_missing])

        # 回归测试 1：rating_source=unknown 若未排除出主队列必须拦截
        bad_unknown = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.10.105",
            rating_source="unknown",
            rating_source_id="unknown",
            exclusion_reason="",
        )
        with self.assertRaises(ValueError):
            validate_manifest_records([bad_unknown])

        # 回归测试 2：缺 WAV（sr=0, duration_sec=0.0, quality_ok=False）允许全量留痕，但必须带 exclusion_reason
        missing_wav_ok = _make_full_manifest_row(
            sample_id="tame_fixture01.LC.11.106",
            sr=0,
            duration_sec=0.0,
            pcm_hash="missing_wav",
            quality_ok=False,
            exclusion_reason="missing_wav",
        )
        validate_manifest_records([missing_wav_ok])

        missing_wav_in_primary = dict(missing_wav_ok, exclusion_reason="")
        with self.assertRaises(ValueError):
            validate_manifest_records([missing_wav_in_primary])

    def test_config_hash_deterministic(self) -> None:
        h1 = compute_config_hash({"b": 2, "a": 1})
        h2 = compute_config_hash({"a": 1, "b": 2})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 12)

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
