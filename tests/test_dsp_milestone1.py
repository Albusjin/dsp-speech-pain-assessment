"""里程碑 1 合成信号与工程门禁单元测试：双通路预处理、三路采样率变体、谱熵 VAD 与 60ms 手写 YIN 基频。"""

import math
import unittest

import numpy as np

from src.dsp_core.features import extract_yin_f0, vad_segment
from src.dsp_core.preprocessing import (
    apply_sampling_variant,
    frame_signal_with_meta,
    measure_signal_qc,
    prepare_dual_branches,
)


class TestMilestone1DspCore(unittest.TestCase):
    """验证预处理双通路、三路采样率限带、谱熵双门限 VAD 与 60ms YIN 基频精度。"""

    def test_dual_branch_and_qc_guard(self) -> None:
        sr = 16000
        t = np.arange(sr) / sr
        raw = 0.05 + 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        src, vt, qc = prepare_dual_branches(raw, pre_emphasis_coeff=0.97)
        self.assertTrue(qc["is_valid"])
        self.assertAlmostEqual(qc["dc_offset"], 0.05, places=3)
        # 声源通路只去直流，保留原始幅值（不强行拉满到 1.0）
        self.assertAlmostEqual(float(np.max(np.abs(src))), 0.25, places=2)
        self.assertEqual(src.shape, vt.shape)

        # 全零信号拦截
        _, _, qc_zero = prepare_dual_branches(np.zeros(1600, dtype=np.float64))
        self.assertFalse(qc_zero["is_valid"])
        self.assertEqual(qc_zero["status"], "all_zero_or_constant")

        # 含 NaN 信号拦截
        bad = raw.copy()
        bad[10] = np.nan
        self.assertFalse(measure_signal_qc(bad)["is_valid"])

    def test_sampling_variants_attenuation(self) -> None:
        sr = 16000
        t = np.arange(sr) / sr
        # 1 kHz 通带 + 5.5 kHz 阻带
        sig = 0.3 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.3 * np.sin(2.0 * np.pi * 5500.0 * t)

        x_full, sr_full = apply_sampling_variant(sig, sr, "16k_full")
        x_lp35, sr_lp35 = apply_sampling_variant(sig, sr, "16k_lp35")
        x_8k, sr_8k = apply_sampling_variant(sig, sr, "8k_lp35")

        self.assertEqual(sr_full, 16000)
        self.assertEqual(sr_lp35, 16000)
        self.assertEqual(sr_8k, 8000)
        self.assertEqual(x_full.size, sr)
        self.assertEqual(x_lp35.size, sr)
        self.assertEqual(x_8k.size, sr // 2)

        # 验证 16k_lp35 在 5.5 kHz 阻带衰减 > 60 dB
        spec_full = np.abs(np.fft.rfft(x_full * np.hanning(sr)))
        spec_lp35 = np.abs(np.fft.rfft(x_lp35 * np.hanning(sr)))
        atten_db = 20.0 * math.log10((spec_lp35[5500] + 1e-12) / (spec_full[5500] + 1e-12))
        self.assertLess(atten_db, -60.0)

    def test_vad_silence_and_synthetic_pause(self) -> None:
        sr = 16000
        # 1. 全静音不得误检语音
        sil = np.zeros(sr, dtype=np.float64)
        sil_meta = frame_signal_with_meta(sil, sr=sr, frame_ms=25.0, hop_ms=10.0)
        sil_res = vad_segment(
            sil_meta["frames"],
            sr=sr,
            valid_frame_mask=sil_meta["valid_frame_mask"],
            frame_centers_sec=sil_meta["frame_centers_sec"],
        )
        self.assertEqual(sil_res["speech_ratio"], 0.0)
        self.assertEqual(sil_res["pause_count"], 0)
        self.assertEqual(sil_res["feature_status"], "no_speech")

        # 2. 构造 [0.2s 静音] + [0.6s 语音] + [0.3s 内部停顿] + [0.6s 语音] + [0.2s 静音]
        def make_tone(dur_s: float, f0: float) -> np.ndarray:
            tt = np.arange(int(sr * dur_s)) / sr
            return 0.2 * (np.sin(2 * np.pi * f0 * tt) + 0.5 * np.sin(2 * np.pi * 2 * f0 * tt))

        synth = np.concatenate([
            np.zeros(int(0.2 * sr)),
            make_tone(0.6, 180.0),
            np.zeros(int(0.3 * sr)),
            make_tone(0.6, 210.0),
            np.zeros(int(0.2 * sr)),
        ])
        meta = frame_signal_with_meta(synth, sr=sr, frame_ms=25.0, hop_ms=10.0)
        res = vad_segment(
            meta["frames"],
            sr=sr,
            valid_frame_mask=meta["valid_frame_mask"],
            frame_centers_sec=meta["frame_centers_sec"],
        )
        self.assertEqual(res["feature_status"], "ok")
        self.assertEqual(res["pause_count"], 1)
        self.assertAlmostEqual(res["pause_mean_ms"], 300.0, delta=35.0)
        self.assertGreater(res["speech_ratio"], 0.55)
        self.assertLess(res["speech_ratio"], 0.72)

    def test_yin_f0_accuracy_and_silence_guard(self) -> None:
        sr = 16000
        # 测试低频男声 (85 Hz)、中频 (155 Hz)、高频女声 (285 Hz)
        for true_f0 in (85.0, 155.0, 285.0):
            t = np.arange(int(0.8 * sr)) / sr
            sig = (
                0.25 * np.sin(2.0 * np.pi * true_f0 * t)
                + 0.15 * np.sin(2.0 * np.pi * 2 * true_f0 * t)
                + 0.08 * np.sin(2.0 * np.pi * 3 * true_f0 * t)
            )
            res = extract_yin_f0(sig, sr=sr, frame_ms=60.0, hop_ms=10.0)
            self.assertGreater(res["voiced_frames"], 50)
            rel_err = abs(res["f0_mean"] - true_f0) / true_f0
            # 工程验收门禁：合成稳态 F0 中位/均值相对误差 <= 1%
            self.assertLess(rel_err, 0.01, msg=f"true_f0={true_f0}, est={res['f0_mean']}")
            expected_st = 12.0 * math.log2(true_f0)
            self.assertAlmostEqual(res["f0_st_median"], expected_st, delta=0.15)

        # 全静音必须返回 0 浊音帧与 NaN，不得产生伪基频
        sil_f0 = extract_yin_f0(np.zeros(int(0.5 * sr), dtype=np.float64), sr=sr)
        self.assertEqual(sil_f0["voiced_frames"], 0)
        self.assertTrue(math.isnan(sil_f0["f0_st_median"]))


if __name__ == "__main__":
    unittest.main()
