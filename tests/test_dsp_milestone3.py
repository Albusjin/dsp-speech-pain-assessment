"""里程碑 3 必过合成门禁与全链路单元测试：Boersma 10 dB HNR、脉冲微扰单调性、削波保护与 39 维整句串联。"""

import math
import unittest

import numpy as np

from src.dsp_core.features import (
    CORE_13_FEATURES,
    extract_f0_and_perturbation,
    extract_utterance_features,
)


def _synthesize_perturbed_glottal(
    sr: int,
    dur_sec: float,
    f0: float,
    jitter_rel: float = 0.0,
    shimmer_rel: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """合成带已知周期抖动（Jitter）与振幅抖动（Shimmer）的准周期语音波形。"""
    rng = np.random.default_rng(seed)
    base_period = sr / f0
    pieces: list[np.ndarray] = []
    total_len = int(round(sr * dur_sec))
    cur = 0
    while cur < total_len:
        # 交替正负抖动确保清晰可测的相邻周期差
        sign = 1.0 if len(pieces) % 2 == 0 else -1.0
        p_len = max(8, int(round(base_period * (1.0 + sign * jitter_rel + 0.1 * jitter_rel * rng.standard_normal()))))
        amp = 0.3 * (1.0 + sign * shimmer_rel)
        phase = np.linspace(0.0, 2.0 * np.pi, p_len, endpoint=False)
        cycle = amp * (np.sin(phase) + 0.45 * np.sin(2.0 * phase) + 0.2 * np.sin(3.0 * phase))
        pieces.append(cycle)
        cur += p_len
    return np.concatenate(pieces)[:total_len]


class TestMilestone3DspCore(unittest.TestCase):
    """验证 Boersma 双归一化 HNR、微扰单调性、削波保护与 39 维全链路串联。"""

    def test_boersma_hnr_10db_mandatory_gate(self) -> None:
        """必过单测：200 Hz 正弦叠加理论 10 dB 白噪声（>=256 帧），复测中位数误差 <= 0.2 dB。"""
        sr = 16000
        dur_sec = 2.7  # ~265 帧 (hop=10ms)
        t = np.arange(int(round(sr * dur_sec))) / sr
        rng = np.random.default_rng(12345)

        tone = 0.3 * np.sin(2.0 * np.pi * 200.0 * t)
        sig_power = float(np.mean(tone ** 2))
        noise_power = sig_power / (10.0 ** (10.0 / 10.0))  # 理论 SNR = 10.0 dB
        noise = rng.normal(0.0, math.sqrt(noise_power), size=t.size)
        noisy = tone + noise

        res = extract_f0_and_perturbation(noisy, sr=sr)
        self.assertGreaterEqual(res["voiced_frames"], 256)
        self.assertAlmostEqual(res["hnr_db"], 10.0, delta=0.2)

    def test_jitter_and_shimmer_monotonicity_and_clip_guard(self) -> None:
        sr = 16000
        s0 = _synthesize_perturbed_glottal(sr, 0.8, 160.0, jitter_rel=0.0, shimmer_rel=0.0)
        s1 = _synthesize_perturbed_glottal(sr, 0.8, 160.0, jitter_rel=0.015, shimmer_rel=0.04)
        s2 = _synthesize_perturbed_glottal(sr, 0.8, 160.0, jitter_rel=0.04, shimmer_rel=0.10)

        r0 = extract_f0_and_perturbation(s0, sr=sr)
        r1 = extract_f0_and_perturbation(s1, sr=sr)
        r2 = extract_f0_and_perturbation(s2, sr=sr)

        # 零微扰底线趋近 0，且随注入幅度严格单调递增
        self.assertLess(r0["jitter_local"], 0.005)
        self.assertLess(r0["shimmer_local"], 0.01)
        self.assertLess(r0["jitter_local"], r1["jitter_local"])
        self.assertLess(r1["jitter_local"], r2["jitter_local"])
        self.assertLess(r0["shimmer_local"], r1["shimmer_local"])
        self.assertLess(r1["shimmer_local"], r2["shimmer_local"])

        # 削波保护：clip_ratio > 0.001 时 Shimmer 与 HNR 必须置 NaN
        r_clip = extract_f0_and_perturbation(s1, sr=sr, clip_ratio=0.01)
        self.assertTrue(math.isnan(r_clip["shimmer_local"]))
        self.assertTrue(math.isnan(r_clip["hnr_db"]))

    def test_extract_utterance_features_full_39dim_and_variants(self) -> None:
        sr = 16000
        sig = _synthesize_perturbed_glottal(sr, 1.0, 180.0, jitter_rel=0.005, shimmer_rel=0.02)
        for variant in ("16k_full", "16k_lp35", "8k_lp35"):
            feats = extract_utterance_features(sig, sr=sr, variant_id=variant, return_spectrogram=True)
            self.assertEqual(feats["variant_id"], variant)
            self.assertEqual(feats["analysis_sr"], 8000 if variant == "8k_lp35" else 16000)
            for col in CORE_13_FEATURES:
                self.assertIn(col, feats)
            for c in range(1, 14):
                self.assertIn(f"mfcc_{c}_mean", feats)
                self.assertIn(f"mfcc_{c}_std", feats)
            self.assertEqual(feats["log_mel_matrix"].shape[0], 64)
            self.assertGreater(feats["log_mel_matrix"].shape[1], 50)
            self.assertIn("aperiodic_high_entropy_ratio", feats)
            self.assertIn("breath_to_voiced_gap_ms", feats)
            self.assertIn("f3_detect_rate", feats)

        # 全静音整句保护 + 回归测试 3：8k_lp35 全零静音失败行 analysis_sr 必须统一为 8000
        sil = extract_utterance_features(np.zeros(sr, dtype=np.float64), sr=sr, variant_id="16k_full")
        self.assertEqual(sil["speech_ratio"], 0.0)
        self.assertEqual(sil["feature_status"], "all_zero_or_constant")
        self.assertEqual(sil["analysis_sr"], 16000)

        sil_8k = extract_utterance_features(np.zeros(sr, dtype=np.float64), sr=sr, variant_id="8k_lp35")
        self.assertEqual(sil_8k["feature_status"], "all_zero_or_constant")
        self.assertEqual(sil_8k["analysis_sr"], 8000)


if __name__ == "__main__":
    unittest.main()
