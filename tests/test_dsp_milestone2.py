"""里程碑 2 合成信号与参考库精度核验单测：Levinson-Durbin LPC 共振峰、Alpha Ratio 与 HTK MFCC。"""

import math
import unittest

import numpy as np
from scipy import signal as sp_signal

from src.dsp_core.features import (
    extract_lpc_formants,
    extract_spectral_mfcc,
    levinson_durbin,
)
from src.dsp_core.preprocessing import (
    apply_window,
    frame_signal_with_meta,
    pre_emphasis,
)


def _synthesize_allpole_vowel(
    sr: int,
    dur_sec: float,
    f0: float,
    formants: list[tuple[float, float]],
) -> np.ndarray:
    """用脉冲列激励级联二阶全极点滤波器，合成已知精确共振峰真值的元音信号。"""
    n = int(round(sr * dur_sec))
    exc = np.zeros(n, dtype=np.float64)
    period = int(round(sr / f0))
    exc[::period] = 1.0

    y = exc.copy()
    for freq, bw in formants:
        r = math.exp(-math.pi * bw / sr)
        theta = 2.0 * math.pi * freq / sr
        a_sec = np.array([1.0, -2.0 * r * math.cos(theta), r * r], dtype=np.float64)
        y = sp_signal.lfilter([1.0], a_sec, y)

    y = y / (np.max(np.abs(y)) + 1e-12) * 0.4
    return y


class TestMilestone2DspCore(unittest.TestCase):
    """验证手写 Levinson-Durbin LPC、共振峰分配、Alpha Ratio 与 HTK MFCC 精度。"""

    def test_levinson_durbin_matches_toeplitz_solve(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.standard_normal(400)
        order = 12
        r = np.array([np.dot(x[: 400 - k], x[k:]) for k in range(order + 1)], dtype=np.float64)
        r[0] *= 1.0 + 1e-6
        a_ld, _, stable = levinson_durbin(r, order=order)
        self.assertTrue(stable)

        # 用精确 Toeplitz 矩阵求逆核对 Yule-Walker 解
        R_mat = np.array([[r[abs(i - j)] for j in range(order)] for i in range(order)], dtype=np.float64)
        a_ref = np.concatenate(([1.0], -np.linalg.solve(R_mat, r[1:])))
        self.assertTrue(np.allclose(a_ld, a_ref, atol=1e-10))

    def test_lpc_formants_synthetic_vowel_and_no_shift_on_missing(self) -> None:
        sr = 16000
        # 合成经典 /a/ 元音：F1=730 Hz, F2=1090 Hz, F3=2440 Hz（加逼真声门带宽）
        true_formants = [(730.0, 100.0), (1090.0, 120.0), (2440.0, 150.0)]
        vowel = _synthesize_allpole_vowel(sr=sr, dur_sec=0.6, f0=120.0, formants=true_formants)
        meta = frame_signal_with_meta(pre_emphasis(vowel, 0.97), sr=sr, frame_ms=25.0, hop_ms=10.0)
        mask = np.ones(meta["frames"].shape[0], dtype=bool)
        mask[:5] = False  # 跳过起始瞬态

        res = extract_lpc_formants(meta["frames"], sr=sr, speech_mask=mask, lpc_order=18)
        self.assertGreater(res["formant_valid_ratio"], 0.9)
        self.assertAlmostEqual(res["f1_median"], 730.0, delta=60.0)
        self.assertAlmostEqual(res["f2_median"], 1090.0, delta=90.0)
        self.assertAlmostEqual(res["f3_median"], 2440.0, delta=150.0)

        # 缺失保护测试：只有 2500 Hz 单个峰时，严禁被前移错配为 F1
        only_f3 = _synthesize_allpole_vowel(sr=sr, dur_sec=0.4, f0=120.0, formants=[(2500.0, 150.0)])
        m3 = frame_signal_with_meta(only_f3, sr=sr, frame_ms=25.0, hop_ms=10.0)
        mask3 = np.ones(m3["frames"].shape[0], dtype=bool)
        mask3[:5] = False
        res3 = extract_lpc_formants(m3["frames"], sr=sr, speech_mask=mask3, lpc_order=10)
        self.assertTrue(math.isnan(res3["f1_median"]))
        self.assertAlmostEqual(res3["f3_median"], 2500.0, delta=150.0)

    def test_alpha_ratio_and_mfcc_vs_librosa(self) -> None:
        sr = 16000
        t = np.arange(int(0.5 * sr)) / sr
        low_dom = 0.4 * np.sin(2 * np.pi * 300.0 * t) + 0.05 * np.sin(2 * np.pi * 2000.0 * t)
        high_dom = 0.05 * np.sin(2 * np.pi * 300.0 * t) + 0.4 * np.sin(2 * np.pi * 2000.0 * t)

        m_low = frame_signal_with_meta(low_dom, sr=sr, frame_ms=25.0, hop_ms=10.0)
        m_high = frame_signal_with_meta(high_dom, sr=sr, frame_ms=25.0, hop_ms=10.0)
        r_low = extract_spectral_mfcc(m_low["frames"], sr=sr, unpreemph_frames=m_low["frames"])
        r_high = extract_spectral_mfcc(m_high["frames"], sr=sr, unpreemph_frames=m_high["frames"])
        # 高频主导信号的 Alpha Ratio 应显著高于低频主导信号
        self.assertGreater(r_high["alpha_ratio_db"], r_low["alpha_ratio_db"] + 25.0)
        self.assertEqual(r_low["log_mel_matrix"].shape[0], 64)

        # 若环境装有 librosa，强制验证同预分帧矩阵下相对 Frobenius 误差 <= 1e-5
        try:
            import librosa
        except ImportError:
            return

        rng = np.random.default_rng(7)
        sig = 0.2 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(t.size)
        frames = frame_signal_with_meta(pre_emphasis(sig, 0.97), sr=sr, frame_ms=25.0, hop_ms=10.0)["frames"]
        win_frames = apply_window(frames, window_type="hamming")

        ours = extract_spectral_mfcc(
            win_frames,
            sr=sr,
            n_mels=64,
            n_mfcc=13,
            already_windowed=True,
            n_fft=512,
            fmin=50.0,
            fmax=7600.0,
        )["mfcc_frames"]

        # 用完全相同的加窗帧矩阵计算 librosa 参考值
        spec_power = np.abs(np.fft.rfft(win_frames, n=512, axis=1)) ** 2  # (T, 257)
        mel_fb_ref = librosa.filters.mel(sr=sr, n_fft=512, n_mels=64, fmin=50.0, fmax=7600.0, htk=True, norm=None)
        log_mel_ref = 10.0 * np.log10(np.maximum(spec_power @ mel_fb_ref.T, 1e-10))
        mfcc_ref = librosa.feature.mfcc(S=log_mel_ref.T, n_mfcc=14, dct_type=2, norm="ortho")[1:].T

        rel_frob = np.linalg.norm(ours - mfcc_ref) / (np.linalg.norm(mfcc_ref) + 1e-12)
        self.assertLessEqual(float(rel_frob), 1e-5, msg=f"MFCC rel_frob={rel_frob}")


if __name__ == "__main__":
    unittest.main()
