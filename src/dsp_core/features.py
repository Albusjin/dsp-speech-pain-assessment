"""纯手写 DSP 声学特征提取核心算子（底层仅使用 NumPy 与 SciPy 基础原语）。

里程碑 1 已实现：
- vad_segment: 能量 + 归一化谱熵 + 底噪地板双门限 VAD 及节律特征
- extract_yin_f0: 60 ms 独立帧长手写 YIN（d(tau), d'(tau), 三点抛物线插值）与半音基频统计
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import signal as sp_signal

from src.dsp_core.preprocessing import (
    apply_sampling_variant,
    apply_window,
    frame_signal_with_meta,
    prepare_dual_branches,
    short_time_energy,
)


def _compute_normalized_spectral_entropy(frames: np.ndarray, n_fft: int) -> np.ndarray:
    """对每帧计算加窗功率谱的归一化谱熵 H_m in [0, 1]。"""
    win_frames = apply_window(frames, window_type="hamming")
    spec = np.fft.rfft(win_frames, n=n_fft, axis=1)
    power = (spec.real ** 2) + (spec.imag ** 2)
    total = np.sum(power, axis=1, keepdims=True)
    # 全零帧记为最大熵 1.0，避免误判为有声结构
    probs = np.where(total > 1e-24, power / np.maximum(total, 1e-24), 1.0 / power.shape[1])
    num_bins = power.shape[1]
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1) / math.log(num_bins)
    return np.clip(entropy, 0.0, 1.0)


def _frame_periodic_peak(frames: np.ndarray, sr: int, f0_min: float = 60.0, f0_max: float = 500.0) -> np.ndarray:
    """快速估算每帧在人声基频滞后范围内的归一化自相关峰值，用于辅助 VAD 判定。"""
    n_frames, frame_len = frames.shape
    tau_min = max(2, int(math.floor(sr / f0_max)))
    tau_max = min(frame_len - 2, int(math.ceil(sr / f0_min)))
    if tau_max <= tau_min:
        return np.zeros(n_frames, dtype=np.float64)

    n_fft = 1 << int(math.ceil(math.log2(2 * frame_len)))
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    spec = np.fft.rfft(centered, n=n_fft, axis=1)
    acf = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, n=n_fft, axis=1)[:, : frame_len]
    r0 = np.maximum(acf[:, 0], 1e-24)
    norm_acf = acf[:, tau_min : tau_max + 1] / r0[:, None]
    peaks = np.max(norm_acf, axis=1)
    peaks = np.where(acf[:, 0] > 1e-16, peaks, 0.0)
    return np.clip(peaks, 0.0, 1.0)


def _merge_short_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """合并首末语音段之间短于 max_gap_frames 的静音间隙。"""
    out = mask.copy()
    idx = np.flatnonzero(out)
    if idx.size < 2 or max_gap_frames <= 0:
        return out
    gaps = np.diff(idx) - 1
    for i, gap_len in enumerate(gaps):
        if 0 < gap_len < max_gap_frames:
            out[idx[i] + 1 : idx[i + 1]] = True
    return out


def _remove_short_islands(mask: np.ndarray, min_island_frames: int) -> np.ndarray:
    """剔除短于 min_island_frames 的孤立语音碎片。"""
    out = mask.copy()
    if min_island_frames <= 1 or not np.any(out):
        return out
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_island_frames:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def vad_segment(
    frames: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
    energy_ratio_low: float = 0.05,
    energy_ratio_high: float = 0.15,
    min_speech_ms: float = 120.0,
    min_pause_ms: float = 150.0,
    spectral_entropy_threshold: float = 0.85,
    noise_floor_dbfs: float = -55.0,
    valid_frame_mask: np.ndarray | None = None,
    frame_centers_sec: np.ndarray | None = None,
) -> dict[str, Any]:
    """能量 + 归一化谱熵 + 底噪地板双门限 VAD，输出 speech_mask 与节律指标。"""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] == 0 or f.shape[1] == 0:
        raise ValueError("frames 必须为非空二维数组。")

    n_frames, frame_len = f.shape
    valid_mask = (
        np.ones(n_frames, dtype=bool)
        if valid_frame_mask is None
        else np.asarray(valid_frame_mask, dtype=bool)
    )
    if frame_centers_sec is None:
        hop_sec = hop_ms / 1000.0
        centers = np.arange(n_frames, dtype=np.float64) * hop_sec + 0.5 * (frame_len - 1) / float(sr)
    else:
        centers = np.asarray(frame_centers_sec, dtype=np.float64)

    n_fft = 512 if sr >= 12000 else 256
    if n_fft < frame_len:
        n_fft = 1 << int(math.ceil(math.log2(frame_len)))

    energy = short_time_energy(f)
    entropy = _compute_normalized_spectral_entropy(f, n_fft=n_fft)
    periodic_peak = _frame_periodic_peak(f, sr=sr)

    valid_energy = energy[valid_mask]
    e95 = float(np.percentile(valid_energy, 95)) if valid_energy.size > 0 else 0.0
    e_floor = 10.0 ** (noise_floor_dbfs / 10.0)
    t_high = max(energy_ratio_high * e95, e_floor)
    t_low = max(energy_ratio_low * e95, e_floor)

    # 起点种子：高门限且具语音结构（低谱熵或明显周期峰）
    seeds = valid_mask & (energy > t_high) & ((entropy < spectral_entropy_threshold) | (periodic_peak >= 0.5))
    low_cond = valid_mask & (energy > t_low)

    speech_mask = np.zeros(n_frames, dtype=bool)
    for seed_idx in np.flatnonzero(seeds):
        if speech_mask[seed_idx]:
            continue
        speech_mask[seed_idx] = True
        left = seed_idx - 1
        while left >= 0 and low_cond[left] and not speech_mask[left]:
            speech_mask[left] = True
            left -= 1
        right = seed_idx + 1
        while right < n_frames and low_cond[right] and not speech_mask[right]:
            speech_mask[right] = True
            right += 1

    min_pause_frames = max(1, int(round(min_pause_ms / hop_ms)))
    min_speech_frames = max(1, int(round(min_speech_ms / hop_ms)))
    speech_mask = _merge_short_gaps(speech_mask, max_gap_frames=min_pause_frames)
    speech_mask = _remove_short_islands(speech_mask, min_island_frames=min_speech_frames)

    n_valid = int(np.sum(valid_mask))
    n_speech = int(np.sum(speech_mask))
    if n_valid == 0 or n_speech == 0:
        return {
            "speech_mask": speech_mask,
            "energy": energy,
            "spectral_entropy": entropy,
            "frame_centers_sec": centers,
            "valid_frames": n_valid,
            "speech_frames": 0,
            "speech_ratio": 0.0,
            "pause_count": 0,
            "pause_rate_hz": float("nan"),
            "pause_mean_ms": float("nan"),
            "pause_max_ms": float("nan"),
            "speaking_rate_proxy": float("nan"),
            "feature_status": "no_speech",
        }

    speech_ratio = float(n_speech / n_valid)
    speech_indices = np.flatnonzero(speech_mask)
    first_sp, last_sp = int(speech_indices[0]), int(speech_indices[-1])

    # 统计首末语音边界之间的内部停顿（>= min_pause_ms）
    internal_pauses_ms: list[float] = []
    i = first_sp
    while i <= last_sp:
        if not speech_mask[i]:
            j = i
            while j <= last_sp and not speech_mask[j]:
                j += 1
            dur_ms = (j - i) * hop_ms
            if dur_ms >= min_pause_ms:
                internal_pauses_ms.append(dur_ms)
            i = j
        else:
            i += 1

    active_span_sec = max(
        (centers[last_sp] - centers[first_sp]) + (hop_ms / 1000.0),
        hop_ms / 1000.0,
    )
    pause_count = len(internal_pauses_ms)
    pause_rate_hz = float(pause_count / active_span_sec)
    pause_mean_ms = float(np.mean(internal_pauses_ms)) if pause_count > 0 else float("nan")
    pause_max_ms = float(np.max(internal_pauses_ms)) if pause_count > 0 else float("nan")

    # 代理语速：平滑对数能量包络寻峰（最小峰距 100ms，突出度 >= 3dB）
    log_env_db = 10.0 * np.log10(np.maximum(energy, 1e-12))
    kernel_len = max(3, int(round(50.0 / hop_ms)) | 1)
    kernel = np.hanning(kernel_len + 2)[1:-1]
    kernel /= np.sum(kernel)
    smooth_env_db = np.convolve(log_env_db, kernel, mode="same")
    min_peak_dist = max(1, int(round(100.0 / hop_ms)))
    peaks, _ = sp_signal.find_peaks(smooth_env_db, distance=min_peak_dist, prominence=3.0)
    speech_peaks = [p for p in peaks if speech_mask[p]]
    speech_dur_sec = n_speech * (hop_ms / 1000.0)
    speaking_rate_proxy = float(len(speech_peaks) / speech_dur_sec) if speech_dur_sec > 0 else float("nan")

    return {
        "speech_mask": speech_mask,
        "energy": energy,
        "spectral_entropy": entropy,
        "frame_centers_sec": centers,
        "valid_frames": n_valid,
        "speech_frames": n_speech,
        "speech_ratio": speech_ratio,
        "pause_count": pause_count,
        "pause_rate_hz": pause_rate_hz,
        "pause_mean_ms": pause_mean_ms,
        "pause_max_ms": pause_max_ms,
        "speaking_rate_proxy": speaking_rate_proxy,
        "feature_status": "ok",
    }


def _align_mask_by_center(
    src_mask: np.ndarray,
    src_centers_sec: np.ndarray,
    dst_centers_sec: np.ndarray,
) -> np.ndarray:
    """按帧中心时刻最近邻对齐 25ms 语音掩码与 60ms 基频帧。"""
    if src_centers_sec.size == 0 or dst_centers_sec.size == 0:
        return np.zeros(dst_centers_sec.size, dtype=bool)
    idx = np.searchsorted(src_centers_sec, dst_centers_sec)
    idx_left = np.clip(idx - 1, 0, src_centers_sec.size - 1)
    idx_right = np.clip(idx, 0, src_centers_sec.size - 1)
    choose_right = np.abs(dst_centers_sec - src_centers_sec[idx_right]) < np.abs(
        dst_centers_sec - src_centers_sec[idx_left]
    )
    nearest = np.where(choose_right, idx_right, idx_left)
    return src_mask[nearest]


def _yin_frame_cmndf(frame: np.ndarray, tau_max: int) -> np.ndarray:
    """手写 YIN 固定窗长差分函数 d(tau) 与累积均值归一化差分 d'(tau)。"""
    n = frame.size
    w = n - tau_max
    if w <= 1:
        return np.ones(tau_max + 1, dtype=np.float64)

    # d(tau) = sum_{j=0}^{W-1} (x[j] - x[j+tau])^2
    # 利用前缀和与 FFT 互相关精确等价计算，零近似误差且快 100 倍
    sq = frame ** 2
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    energy_0 = csum[w] - csum[0]
    taus = np.arange(0, tau_max + 1, dtype=np.int64)
    energy_tau = csum[taus + w] - csum[taus]

    n_fft = 1 << int(math.ceil(math.log2(n + w)))
    x0 = np.zeros(n_fft, dtype=np.float64)
    x0[:w] = frame[:w]
    x_full = np.zeros(n_fft, dtype=np.float64)
    x_full[:n] = frame

    cross = np.fft.irfft(np.conj(np.fft.rfft(x0)) * np.fft.rfft(x_full), n=n_fft)[: tau_max + 1]
    d = np.maximum(energy_0 + energy_tau - 2.0 * cross, 0.0)
    d[0] = 0.0

    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    cum_d = np.cumsum(d[1:])
    nonzero = cum_d > 1e-24
    idx = np.arange(1, tau_max + 1, dtype=np.float64)
    cmndf[1:] = np.where(nonzero, d[1:] * idx / np.maximum(cum_d, 1e-24), 1.0)
    return cmndf


def extract_yin_f0(
    signal_no_dc: np.ndarray,
    sr: int,
    speech_mask_25ms: np.ndarray | None = None,
    speech_centers_sec: np.ndarray | None = None,
    frame_ms: float = 60.0,
    hop_ms: float = 10.0,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
    yin_threshold: float = 0.15,
    noise_floor_dbfs: float = -55.0,
) -> dict[str, Any]:
    """60 ms 独立帧长纯手写 YIN 基频追踪与半音统计量提取。"""
    x = np.asarray(signal_no_dc, dtype=np.float64)
    meta = frame_signal_with_meta(x, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)
    frames = meta["frames"]
    centers = meta["frame_centers_sec"]
    valid_samples = meta["valid_samples_per_frame"]
    n_frames, frame_len = frames.shape

    if speech_mask_25ms is not None and speech_centers_sec is not None:
        active_mask = _align_mask_by_center(
            np.asarray(speech_mask_25ms, dtype=bool),
            np.asarray(speech_centers_sec, dtype=np.float64),
            centers,
        )
    else:
        active_mask = np.ones(n_frames, dtype=bool)

    tau_min = max(2, int(math.floor(sr / f0_max)))
    tau_max = min(frame_len // 2, int(math.ceil(sr / f0_min)))
    e_floor = 10.0 ** (noise_floor_dbfs / 10.0)

    f0_hz = np.full(n_frames, np.nan, dtype=np.float64)
    f0_st = np.full(n_frames, np.nan, dtype=np.float64)
    voiced_mask = np.zeros(n_frames, dtype=bool)
    min_cmndf = np.ones(n_frames, dtype=np.float64)

    for i in range(n_frames):
        if not active_mask[i] or valid_samples[i] < (2 * tau_min + 2):
            continue
        frame = frames[i]
        if float(np.mean(frame ** 2)) <= e_floor:
            continue
        if tau_max <= tau_min:
            continue

        cmndf = _yin_frame_cmndf(frame, tau_max=tau_max)
        search_slice = cmndf[tau_min : tau_max + 1]
        if search_slice.size == 0:
            continue
        min_val = float(np.min(search_slice))
        min_cmndf[i] = min_val
        if min_val >= yin_threshold:
            continue

        # 寻找首个低于阈值的局部极小点（标准 YIN 绝对阈值规则）
        below = np.flatnonzero(search_slice < yin_threshold)
        tau = int(below[0]) + tau_min
        while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
            tau += 1

        # 三点抛物线插值细化亚样点周期
        if tau_min < tau < tau_max:
            y_prev, y_curr, y_next = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
            denom = y_prev - 2.0 * y_curr + y_next
            if abs(denom) > 1e-12:
                delta = 0.5 * (y_prev - y_next) / denom
                delta = max(-0.5, min(0.5, delta))
                tau_hat = tau + delta
            else:
                tau_hat = float(tau)
        else:
            tau_hat = float(tau)

        freq = float(sr / tau_hat)
        if f0_min <= freq <= f0_max:
            f0_hz[i] = freq
            f0_st[i] = 12.0 * math.log2(freq)
            voiced_mask[i] = True

    voiced_idx = np.flatnonzero(voiced_mask)
    n_voiced = int(voiced_idx.size)
    voiced_ms = float(n_voiced * hop_ms)

    if n_voiced == 0:
        return {
            "f0_hz_track": f0_hz,
            "f0_st_track": f0_st,
            "voiced_mask": voiced_mask,
            "yin_min_cmndf": min_cmndf,
            "frame_centers_sec": centers,
            "voiced_frames": 0,
            "voiced_ms": 0.0,
            "f0_st_median": float("nan"),
            "f0_st_iqr": float("nan"),
            "f0_st_slope": float("nan"),
            "f0_mean": float("nan"),
            "f0_std": float("nan"),
            "f0_min": float("nan"),
            "f0_max": float("nan"),
            "f0_slope": float("nan"),
        }

    v_hz = f0_hz[voiced_idx]
    v_st = f0_st[voiced_idx]
    v_t = centers[voiced_idx]

    f0_st_median = float(np.median(v_st))
    f0_st_iqr = float(np.percentile(v_st, 75) - np.percentile(v_st, 25)) if n_voiced >= 2 else float("nan")

    # 线性斜率要求至少 5 个有效浊音帧且首末跨度 >= 100 ms
    time_span = float(v_t[-1] - v_t[0])
    if n_voiced >= 5 and time_span >= 0.10:
        t_centered = v_t - np.mean(v_t)
        denom_t = float(np.sum(t_centered ** 2))
        f0_st_slope = float(np.sum(t_centered * (v_st - np.mean(v_st))) / denom_t) if denom_t > 0 else float("nan")
        f0_hz_slope = float(np.sum(t_centered * (v_hz - np.mean(v_hz))) / denom_t) if denom_t > 0 else float("nan")
    else:
        f0_st_slope = float("nan")
        f0_hz_slope = float("nan")

    return {
        "f0_hz_track": f0_hz,
        "f0_st_track": f0_st,
        "voiced_mask": voiced_mask,
        "yin_min_cmndf": min_cmndf,
        "frame_centers_sec": centers,
        "voiced_frames": n_voiced,
        "voiced_ms": voiced_ms,
        "f0_st_median": f0_st_median,
        "f0_st_iqr": f0_st_iqr,
        "f0_st_slope": f0_st_slope,
        "f0_mean": float(np.mean(v_hz)),
        "f0_std": float(np.std(v_hz)) if n_voiced >= 2 else float("nan"),
        "f0_min": float(np.min(v_hz)),
        "f0_max": float(np.max(v_hz)),
        "f0_slope": f0_hz_slope,
    }


def _parabolic_peak_offset(y_prev: float, y_curr: float, y_next: float) -> float:
    """三点抛物线插值求极值点亚样点偏移，限幅于 [-0.5, 0.5]。"""
    denom = y_prev - 2.0 * y_curr + y_next
    if abs(denom) <= 1e-12:
        return 0.0
    delta = 0.5 * (y_prev - y_next) / denom
    return max(-0.5, min(0.5, float(delta)))


def _boersma_hnr_frame(
    frame: np.ndarray,
    sr: int,
    f0_hz: float,
    window: np.ndarray,
    r_win_norm: np.ndarray,
) -> float:
    """Boersma (1993) 双归一化自相关 HNR：除以窗函数自相关消除有限窗负偏。"""
    centered = frame - float(np.mean(frame))
    a = centered * window
    n = a.size
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    spec = np.fft.rfft(a, n=n_fft)
    r_a = np.fft.irfft(spec.real ** 2 + spec.imag ** 2, n=n_fft)[:n]
    if r_a[0] <= 1e-20:
        return float("nan")

    tau_est = float(sr / f0_hz)
    # 在局部 F0 对应滞后 ±15% 范围内精搜自相关主峰并用抛物线细化
    lo = max(2, int(math.floor(tau_est * 0.85)))
    hi = min(n - 2, int(math.ceil(tau_est * 1.15)))
    if hi <= lo:
        return float("nan")

    r_norm = np.zeros(hi + 2, dtype=np.float64)
    denom_w = r_win_norm[: hi + 2]
    valid_w = denom_w > 1e-6
    r_norm[valid_w] = (r_a[: hi + 2][valid_w] / r_a[0]) / denom_w[valid_w]

    peak_idx = lo + int(np.argmax(r_norm[lo : hi + 1]))
    if lo < peak_idx < hi:
        y_p, y_c, y_n = r_norm[peak_idx - 1], r_norm[peak_idx], r_norm[peak_idx + 1]
        delta = _parabolic_peak_offset(y_p, y_c, y_n)
        r_peak = float(y_c - 0.25 * (y_p - y_n) * delta)
    else:
        r_peak = float(r_norm[peak_idx])

    r_clipped = max(1e-4, min(0.9999, r_peak))
    return float(10.0 * math.log10(r_clipped / (1.0 - r_clipped)))


def extract_perturbation_and_hnr(
    signal_no_dc: np.ndarray,
    sr: int,
    yin_result: dict[str, Any],
    frame_ms: float = 60.0,
    hop_ms: float = 10.0,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
    clip_ratio: float = 0.0,
    min_segment_ms: float = 100.0,
    min_cycle_pairs: int = 10,
) -> dict[str, Any]:
    """时域局部互相关声门脉冲追踪 Jitter/Shimmer 与 Boersma 双归一化 HNR。"""
    x = np.asarray(signal_no_dc, dtype=np.float64)
    voiced_mask = np.asarray(yin_result["voiced_mask"], dtype=bool)
    f0_track = np.asarray(yin_result["f0_hz_track"], dtype=np.float64)
    centers_sec = np.asarray(yin_result["frame_centers_sec"], dtype=np.float64)
    n_frames = voiced_mask.size

    # 1. Boersma 双归一化 HNR（在全部高置信浊音帧上计算中位数）
    meta = frame_signal_with_meta(x, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)
    frames = meta["frames"]
    frame_len = frames.shape[1]
    win = np.hanning(frame_len)
    n_fft_w = 1 << int(math.ceil(math.log2(2 * frame_len)))
    spec_w = np.fft.rfft(win, n=n_fft_w)
    r_w = np.fft.irfft(spec_w.real ** 2 + spec_w.imag ** 2, n=n_fft_w)[:frame_len]
    r_win_norm = r_w / max(float(r_w[0]), 1e-24)

    hnr_vals: list[float] = []
    if clip_ratio <= 0.001:
        for i in np.flatnonzero(voiced_mask):
            f0_i = float(f0_track[i])
            if not math.isfinite(f0_i) or f0_i <= 0.0:
                continue
            h_i = _boersma_hnr_frame(frames[i], sr=sr, f0_hz=f0_i, window=win, r_win_norm=r_win_norm)
            if math.isfinite(h_i):
                hnr_vals.append(h_i)
    hnr_db = float(np.median(hnr_vals)) if hnr_vals else float("nan")

    # 2. 时域局部波形互相关追踪相邻声门脉冲（严禁跨段做差，严禁拿帧 F0 差冒充 Jitter）
    min_seg_frames = max(1, int(round(min_segment_ms / hop_ms)))
    t_min_sec = 1.0 / f0_max
    t_max_sec = 1.0 / f0_min

    all_t_diffs: list[float] = []
    all_t_vals: list[float] = []
    all_a_diffs: list[float] = []
    all_a_vals: list[float] = []
    total_valid_cycles = 0

    idx = 0
    while idx < n_frames:
        if not voiced_mask[idx]:
            idx += 1
            continue
        end_idx = idx
        while end_idx < n_frames and voiced_mask[end_idx]:
            end_idx += 1

        if (end_idx - idx) >= min_seg_frames:
            seg_start = max(0, int(round((centers_sec[idx] - 0.5 * hop_ms / 1000.0) * sr)))
            seg_end = min(x.size, int(round((centers_sec[end_idx - 1] + 0.5 * hop_ms / 1000.0) * sr)))
            if seg_end - seg_start > int(round(2.5 * sr / f0_min)):
                # 起始锚点：在首周期内找主极值点
                f0_init = float(np.median(f0_track[idx:end_idx]))
                t0_samp = max(4, int(round(sr / f0_init)))
                init_end = min(seg_end, seg_start + t0_samp)
                anchor = seg_start + int(np.argmax(np.abs(x[seg_start:init_end])))
                pulse_times: list[float] = [float(anchor)]

                curr_t = float(anchor)
                while True:
                    # 根据当前时刻查询局部 F0 周期
                    frame_pos = int(np.clip(round((curr_t / sr - centers_sec[0]) / (hop_ms / 1000.0)), idx, end_idx - 1))
                    f0_loc = float(f0_track[frame_pos]) if math.isfinite(f0_track[frame_pos]) else f0_init
                    t_loc = sr / max(f0_min, min(f0_max, f0_loc))

                    half_w = max(4, int(round(0.4 * t_loc)))
                    c_int = int(round(curr_t))
                    if c_int - half_w < 0 or c_int + half_w + 1 > x.size:
                        break
                    tmpl = x[c_int - half_w : c_int + half_w + 1]
                    tmpl_norm = float(np.linalg.norm(tmpl))
                    if tmpl_norm <= 1e-12:
                        break

                    lag_lo = max(int(math.floor(sr / f0_max)), int(math.floor(0.75 * t_loc)))
                    lag_hi = min(int(math.ceil(sr / f0_min)), int(math.ceil(1.25 * t_loc)))
                    if c_int + lag_hi + half_w + 1 > seg_end:
                        break
                    if lag_hi <= lag_lo:
                        break

                    # 局部互相关寻峰
                    corrs = np.empty(lag_hi - lag_lo + 1, dtype=np.float64)
                    for k_lag, lag in enumerate(range(lag_lo, lag_hi + 1)):
                        cand = x[c_int + lag - half_w : c_int + lag + half_w + 1]
                        c_norm = float(np.linalg.norm(cand))
                        corrs[k_lag] = float(np.dot(tmpl, cand) / (tmpl_norm * c_norm)) if c_norm > 1e-12 else -1.0

                    best_k = int(np.argmax(corrs))
                    if corrs[best_k] < 0.5:
                        break
                    best_lag = lag_lo + best_k
                    if 0 < best_k < corrs.size - 1:
                        delta = _parabolic_peak_offset(corrs[best_k - 1], corrs[best_k], corrs[best_k + 1])
                        lag_hat = best_lag + delta
                    else:
                        lag_hat = float(best_lag)

                    next_t = curr_t + lag_hat
                    if next_t >= seg_end:
                        break
                    pulse_times.append(next_t)
                    curr_t = next_t

                # 提取连续周期 T_i 与周期内峰峰幅值 A_i，严格断链检查
                if len(pulse_times) >= 3:
                    periods: list[float] = []
                    amps: list[float] = []
                    for p_i in range(1, len(pulse_times)):
                        t_sec = (pulse_times[p_i] - pulse_times[p_i - 1]) / float(sr)
                        s0 = max(0, int(math.floor(pulse_times[p_i - 1])))
                        s1 = min(x.size, int(math.ceil(pulse_times[p_i])) + 1)
                        seg_w = x[s0:s1]
                        amp = float(np.max(seg_w) - np.min(seg_w)) if seg_w.size > 0 else 0.0
                        periods.append(t_sec)
                        amps.append(amp)

                    for c_i in range(1, len(periods)):
                        t_prev, t_curr = periods[c_i - 1], periods[c_i]
                        a_prev, a_curr = amps[c_i - 1], amps[c_i]
                        if not (t_min_sec <= t_prev <= t_max_sec and t_min_sec <= t_curr <= t_max_sec):
                            continue
                        if a_prev <= 1e-8 or a_curr <= 1e-8:
                            continue
                        t_ratio = max(t_curr / t_prev, t_prev / t_curr)
                        a_ratio = max(a_curr / a_prev, a_prev / a_curr)
                        if t_ratio <= 1.3 and a_ratio <= 1.6:
                            all_t_diffs.append(abs(t_curr - t_prev))
                            all_t_vals.append(0.5 * (t_prev + t_curr))
                            all_a_diffs.append(abs(a_curr - a_prev))
                            all_a_vals.append(0.5 * (a_prev + a_curr))
                    total_valid_cycles += len(periods)

        idx = end_idx

    valid_pairs = len(all_t_diffs)
    if valid_pairs >= min_cycle_pairs and np.mean(all_t_vals) > 0.0:
        jitter_local = float(np.mean(all_t_diffs) / np.mean(all_t_vals))
        if clip_ratio <= 0.001 and np.mean(all_a_vals) > 0.0:
            shimmer_local = float(np.mean(all_a_diffs) / np.mean(all_a_vals))
        else:
            shimmer_local = float("nan")
    else:
        jitter_local = float("nan")
        shimmer_local = float("nan")

    return {
        "jitter_local": jitter_local,
        "shimmer_local": shimmer_local,
        "hnr_db": hnr_db,
        "valid_cycles": total_valid_cycles,
        "valid_cycle_pairs": valid_pairs,
    }


def extract_f0_and_perturbation(
    signal: np.ndarray,
    sr: int,
    speech_mask: np.ndarray | None = None,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
    speech_centers_sec: np.ndarray | None = None,
    clip_ratio: float = 0.0,
) -> dict[str, Any]:
    """串联 60ms YIN 基频与时域脉冲追踪 Jitter/Shimmer/HNR。"""
    yin_res = extract_yin_f0(
        signal,
        sr=sr,
        speech_mask_25ms=speech_mask,
        speech_centers_sec=speech_centers_sec,
        f0_min=f0_min,
        f0_max=f0_max,
    )
    pert_res = extract_perturbation_and_hnr(
        signal,
        sr=sr,
        yin_result=yin_res,
        f0_min=f0_min,
        f0_max=f0_max,
        clip_ratio=clip_ratio,
    )
    return {**yin_res, **pert_res}


def levinson_durbin(r: np.ndarray, order: int) -> tuple[np.ndarray, float, bool]:
    """纯手写 Levinson-Durbin 递推求解全极点 LPC 系数 A(z) = 1 + sum_{k=1}^p a_k z^{-k}。

    返回 (a, error, is_stable)；若反射系数 |k_i| >= 1 或能量退化则标记 is_stable=False。
    """
    if r.size <= order or r[0] <= 1e-24:
        return np.array([1.0], dtype=np.float64), 0.0, False

    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    err = float(r[0])

    for m in range(1, order + 1):
        acc = float(r[m])
        if m > 1:
            acc += float(np.dot(a[1:m], r[m - 1 : 0 : -1]))
        if err <= 1e-24:
            return a[:m], err, False
        k_m = -acc / err
        if not math.isfinite(k_m) or abs(k_m) >= 1.0:
            return a[:m], err, False

        prev = a[1:m].copy()
        a[1:m] = prev + k_m * prev[::-1]
        a[m] = k_m
        err *= 1.0 - k_m * k_m
        if err <= 1e-24:
            return a[: m + 1], err, False

    return a, err, True


def _assign_formants_frame(
    candidates: list[tuple[float, float]],
    prev_formants: tuple[float | None, float | None, float | None],
    max_passband_hz: float,
) -> tuple[float | None, float | None, float | None]:
    """结合频段窗与轨迹连续性分配 F1/F2/F3，严禁缺阶时将高阶共振峰前移顶替。"""
    f3_hi = min(4500.0, max_passband_hz)
    f2_hi = min(3500.0, max_passband_hz)
    f1_hi = min(1200.0, max_passband_hz)

    windows = (
        (150.0, f1_hi),
        (500.0, f2_hi),
        (1300.0, f3_hi),
    )
    anchors = (500.0, 1500.0, 2500.0)
    targets = tuple(
        prev_formants[i] if prev_formants[i] is not None else anchors[i]
        for i in range(3)
    )

    # 每个共振峰槽位的候选列表（含 None 表示该阶缺失）
    slot_cands: list[list[tuple[float, float] | None]] = []
    for lo, hi in windows:
        valid = [c for c in candidates if lo <= c[0] <= hi]
        slot_cands.append([None] + valid)

    best_score = -1e18
    best_choice: tuple[float | None, float | None, float | None] = (None, None, None)

    for c1 in slot_cands[0]:
        for c2 in slot_cands[1]:
            if c1 is not None and c2 is not None and c2[0] <= c1[0] + 150.0:
                continue
            for c3 in slot_cands[2]:
                if c2 is not None and c3 is not None and c3[0] <= c2[0] + 150.0:
                    continue
                if c1 is not None and c3 is not None and c3[0] <= c1[0] + 300.0:
                    continue

                score = 0.0
                for idx, c in enumerate((c1, c2, c3)):
                    if c is None:
                        continue
                    freq, bw = c
                    # 匹配奖励 - 相对连续性/锚点偏离惩罚 - 宽带宽惩罚
                    scale = 350.0 if idx == 0 else (600.0 if idx == 1 else 700.0)
                    score += 1.5 - abs(freq - targets[idx]) / scale - (bw / 1000.0)
                if score > best_score:
                    best_score = score
                    best_choice = (
                        c1[0] if c1 is not None else None,
                        c2[0] if c2 is not None else None,
                        c3[0] if c3 is not None else None,
                    )

    return best_choice


def extract_lpc_formants(
    frames: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    lpc_order: int = 18,
    voiced_mask: np.ndarray | None = None,
    already_windowed: bool = False,
    max_passband_hz: float | None = None,
    diag_load: float = 1e-6,
    bw_min_hz: float = 40.0,
    bw_max_hz: float = 500.0,
) -> dict[str, Any]:
    """对预加重浊音帧执行对角加载 Levinson-Durbin LPC 求根，提取 F1/F2/F3 统计量与检出率。"""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] == 0:
        raise ValueError("frames 必须为非空二维数组。")

    n_frames, frame_len = f.shape
    active = (
        np.asarray(voiced_mask, dtype=bool)
        if voiced_mask is not None
        else np.asarray(speech_mask, dtype=bool)
    )
    if active.size != n_frames:
        raise ValueError(f"掩码长度 ({active.size}) 与帧数 ({n_frames}) 不一致。")

    win_frames = f if already_windowed else apply_window(f, window_type="hamming")
    passband = float(max_passband_hz) if max_passband_hz is not None else (0.5 * sr - 200.0)

    f1_track = np.full(n_frames, np.nan, dtype=np.float64)
    f2_track = np.full(n_frames, np.nan, dtype=np.float64)
    f3_track = np.full(n_frames, np.nan, dtype=np.float64)

    prev_formants: tuple[float | None, float | None, float | None] = (None, None, None)
    active_indices = np.flatnonzero(active)

    for idx in active_indices:
        x = win_frames[idx]
        if float(np.dot(x, x)) <= 1e-20:
            prev_formants = (None, None, None)
            continue

        # 计算自相关 R[0..p] 并施加对角加载保障 Toeplitz 矩阵正定
        r = np.empty(lpc_order + 1, dtype=np.float64)
        for lag in range(lpc_order + 1):
            r[lag] = float(np.dot(x[: frame_len - lag], x[lag:]))
        r[0] *= 1.0 + diag_load

        a, _, stable = levinson_durbin(r, order=lpc_order)
        if not stable:
            continue

        roots = np.roots(a)
        candidates: list[tuple[float, float]] = []
        for z in roots:
            if z.imag <= 0.0:
                continue
            mag = abs(z)
            if mag <= 1e-6 or mag >= 1.0:
                continue
            freq = float(sr * math.atan2(z.imag, z.real) / (2.0 * math.pi))
            bw = float(-sr * math.log(mag) / math.pi)
            if bw_min_hz <= bw <= bw_max_hz and 150.0 <= freq <= passband:
                candidates.append((freq, bw))

        candidates.sort(key=lambda c: c[0])
        f1, f2, f3 = _assign_formants_frame(candidates, prev_formants, max_passband_hz=passband)
        if f1 is not None:
            f1_track[idx] = f1
        if f2 is not None:
            f2_track[idx] = f2
        if f3 is not None:
            f3_track[idx] = f3
        prev_formants = (
            f1 if f1 is not None else prev_formants[0],
            f2 if f2 is not None else prev_formants[1],
            f3 if f3 is not None else prev_formants[2],
        )

    def _stats(track: np.ndarray) -> tuple[float, float, float, float]:
        if active_indices.size == 0:
            return float("nan"), float("nan"), float("nan"), 0.0
        vals = track[active_indices]
        valid = vals[np.isfinite(vals)]
        rate = float(valid.size / active_indices.size)
        if valid.size == 0:
            return float("nan"), float("nan"), float("nan"), rate
        return (
            float(np.median(valid)),
            float(np.mean(valid)),
            float(np.std(valid)) if valid.size >= 2 else float("nan"),
            rate,
        )

    f1_med, f1_mean, f1_std, f1_rate = _stats(f1_track)
    f2_med, f2_mean, f2_std, f2_rate = _stats(f2_track)
    f3_med, f3_mean, f3_std, f3_rate = _stats(f3_track)

    if active_indices.size > 0:
        both_f1_f2 = np.isfinite(f1_track[active_indices]) & np.isfinite(f2_track[active_indices])
        formant_valid_ratio = float(np.mean(both_f1_f2))
    else:
        formant_valid_ratio = 0.0

    return {
        "f1_median": f1_med,
        "f2_median": f2_med,
        "f3_median": f3_med,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "f2_mean": f2_mean,
        "f2_std": f2_std,
        "f3_mean": f3_mean,
        "f3_std": f3_std,
        "formant_valid_ratio": formant_valid_ratio,
        "f1_detect_rate": f1_rate,
        "f2_detect_rate": f2_rate,
        "f3_detect_rate": f3_rate,
        "f1_track": f1_track,
        "f2_track": f2_track,
        "f3_track": f3_track,
    }


def _hz_to_htk_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _htk_mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def htk_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float | None = None,
) -> np.ndarray:
    """手写无面积归一化 HTK 三角 Mel 滤波器组，形状 (n_mels, 1 + n_fft // 2)。"""
    f_hi = float(fmax) if fmax is not None else 0.5 * sr
    mel_min = float(_hz_to_htk_mel(fmin))
    mel_max = float(_hz_to_htk_mel(f_hi))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = _htk_mel_to_hz(mel_pts)

    n_bins = 1 + n_fft // 2
    fftfreqs = np.linspace(0.0, 0.5 * sr, n_bins, dtype=np.float64)
    weights = np.zeros((n_mels, n_bins), dtype=np.float64)

    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fftfreqs - f_left) / max(f_center - f_left, 1e-12)
        upper = (f_right - fftfreqs) / max(f_right - f_center, 1e-12)
        weights[m] = np.maximum(0.0, np.minimum(lower, upper))

    return weights


def dct2_ortho_matrix(n_ceps: int, n_mels: int) -> np.ndarray:
    """手写正交 DCT-II 变换矩阵，形状 (n_ceps, n_mels)。"""
    k = np.arange(n_ceps, dtype=np.float64)[:, None]
    n = np.arange(n_mels, dtype=np.float64)[None, :]
    basis = np.cos(math.pi * k * (n + 0.5) / float(n_mels))
    scale = np.full((n_ceps, 1), math.sqrt(2.0 / n_mels), dtype=np.float64)
    scale[0, 0] = math.sqrt(1.0 / n_mels)
    return scale * basis


def extract_spectral_mfcc(
    frames: np.ndarray,
    sr: int,
    n_mels: int = 64,
    n_mfcc: int = 13,
    include_deltas: bool = False,
    speech_mask: np.ndarray | None = None,
    unpreemph_frames: np.ndarray | None = None,
    already_windowed: bool = False,
    n_fft: int | None = None,
    fmin: float = 50.0,
    fmax: float | None = None,
    alpha_low_band: tuple[float, float] = (50.0, 1000.0),
    alpha_high_band: tuple[float, float] = (1000.0, 3500.0),
) -> dict[str, Any]:
    """提取未预加重 Alpha Ratio/质心/滚降 与 预加重手写 HTK MFCC (C1..C13) 及 64xT Log-Mel。"""
    f_pre = np.asarray(frames, dtype=np.float64)
    if f_pre.ndim != 2 or f_pre.shape[0] == 0:
        raise ValueError("frames 必须为非空二维数组。")

    n_frames, frame_len = f_pre.shape
    fft_size = int(n_fft) if n_fft is not None else (512 if sr >= 12000 else 256)
    if fft_size < frame_len:
        fft_size = 1 << int(math.ceil(math.log2(frame_len)))

    active = np.ones(n_frames, dtype=bool) if speech_mask is None else np.asarray(speech_mask, dtype=bool)
    win_pre = f_pre if already_windowed else apply_window(f_pre, window_type="hamming")

    # 1. 预加重通路：功率谱 -> HTK Mel -> 10*log10 -> 正交 DCT-II
    spec_pre = np.fft.rfft(win_pre, n=fft_size, axis=1)
    power_pre = (spec_pre.real ** 2) + (spec_pre.imag ** 2)

    mel_fb = htk_mel_filterbank(sr=sr, n_fft=fft_size, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel_power = power_pre @ mel_fb.T  # (T, n_mels)
    log_mel = 10.0 * np.log10(np.maximum(mel_power, 1e-10))  # 不截断动态范围

    dct_mat = dct2_ortho_matrix(n_ceps=n_mfcc + 1, n_mels=n_mels)
    mfcc_all = log_mel @ dct_mat.T  # (T, n_mfcc + 1), 含 C0..C13
    mfcc_c1_c13 = mfcc_all[:, 1 : n_mfcc + 1]  # 排除 C0

    # 2. 未预加重通路：Alpha Ratio、谱质心、85% 滚降
    if unpreemph_frames is not None:
        f_src = np.asarray(unpreemph_frames, dtype=np.float64)
        win_src = apply_window(f_src, window_type="hamming")
        spec_src = np.fft.rfft(win_src, n=fft_size, axis=1)
        power_src = (spec_src.real ** 2) + (spec_src.imag ** 2)
    else:
        power_src = power_pre

    freqs = np.linspace(0.0, 0.5 * sr, 1 + fft_size // 2, dtype=np.float64)
    out: dict[str, Any] = {
        "log_mel_matrix": log_mel.T,  # 形状 (n_mels, T) 供轻量 2D-CNN 读取
        "mfcc_frames": mfcc_c1_c13,
    }

    if not np.any(active):
        out["alpha_ratio_db"] = float("nan")
        out["spectral_centroid_mean"] = float("nan")
        out["spectral_rolloff_mean"] = float("nan")
        for c in range(1, n_mfcc + 1):
            out[f"mfcc_{c}_mean"] = float("nan")
            out[f"mfcc_{c}_std"] = float("nan")
        return out

    act_power_src = power_src[active]
    low_bins = (freqs >= alpha_low_band[0]) & (freqs < alpha_low_band[1])
    high_bins = (freqs >= alpha_high_band[0]) & (freqs <= min(alpha_high_band[1], 0.5 * sr))
    p_low = float(np.sum(act_power_src[:, low_bins]))
    p_high = float(np.sum(act_power_src[:, high_bins]))
    if p_low > 1e-24 and p_high > 1e-24:
        out["alpha_ratio_db"] = float(10.0 * math.log10(p_high / p_low))
    else:
        out["alpha_ratio_db"] = float("nan")

    frame_totals = np.sum(act_power_src, axis=1)
    valid_p = frame_totals > 1e-24
    if np.any(valid_p):
        p_valid = act_power_src[valid_p]
        totals_valid = frame_totals[valid_p]
        centroids = (p_valid @ freqs) / totals_valid
        out["spectral_centroid_mean"] = float(np.mean(centroids))

        cum_p = np.cumsum(p_valid, axis=1)
        rolloff_idx = np.argmax(cum_p >= 0.85 * totals_valid[:, None], axis=1)
        out["spectral_rolloff_mean"] = float(np.mean(freqs[rolloff_idx]))
    else:
        out["spectral_centroid_mean"] = float("nan")
        out["spectral_rolloff_mean"] = float("nan")

    act_mfcc = mfcc_c1_c13[active]
    means = np.mean(act_mfcc, axis=0)
    stds = np.std(act_mfcc, axis=0, ddof=0)
    for c in range(1, n_mfcc + 1):
        out[f"mfcc_{c}_mean"] = float(means[c - 1])
        out[f"mfcc_{c}_std"] = float(stds[c - 1])

    if include_deltas:
        # 仅在连续有效语音段内用 ±2 帧正交回归计算差分，并以 RMS 汇总
        deltas = np.full_like(mfcc_c1_c13, np.nan)
        for t_idx in range(2, n_frames - 2):
            if np.all(active[t_idx - 2 : t_idx + 3]):
                deltas[t_idx] = (
                    2.0 * (mfcc_c1_c13[t_idx + 2] - mfcc_c1_c13[t_idx - 2])
                    + (mfcc_c1_c13[t_idx + 1] - mfcc_c1_c13[t_idx - 1])
                ) / 10.0
        valid_d = np.all(np.isfinite(deltas), axis=1)
        for c in range(1, n_mfcc + 1):
            if np.any(valid_d):
                out[f"dmfcc_{c}_rms"] = float(np.sqrt(np.mean(deltas[valid_d, c - 1] ** 2)))
            else:
                out[f"dmfcc_{c}_rms"] = float("nan")

    return out


def extract_breath_proxies(
    energy: np.ndarray,
    spectral_entropy: np.ndarray,
    periodic_peak: np.ndarray,
    valid_mask: np.ndarray,
    voiced_25ms: np.ndarray,
    frame_centers_sec: np.ndarray,
    hop_ms: float = 10.0,
    noise_floor_dbfs: float = -55.0,
    entropy_threshold: float = 0.80,
    periodic_max: float = 0.40,
    min_burst_ms: float = 80.0,
) -> dict[str, float]:
    """提取呼吸消融 R2 专用代理特征：非周期高熵活动占比与距最近浊音间隔（ms）。"""
    e_floor = 10.0 ** (noise_floor_dbfs / 10.0)
    raw_mask = (
        valid_mask
        & (energy > e_floor)
        & (spectral_entropy > entropy_threshold)
        & (periodic_peak < periodic_max)
    )
    min_frames = max(1, int(round(min_burst_ms / hop_ms)))
    burst_mask = _remove_short_islands(raw_mask, min_island_frames=min_frames)

    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {
            "aperiodic_high_entropy_ratio": float("nan"),
            "breath_to_voiced_gap_ms": float("nan"),
        }

    ratio = float(np.sum(burst_mask) / n_valid)
    voiced_times = frame_centers_sec[voiced_25ms]
    if not np.any(burst_mask) or voiced_times.size == 0:
        return {
            "aperiodic_high_entropy_ratio": ratio,
            "breath_to_voiced_gap_ms": float("nan"),
        }

    # 计算每个连续非周期高熵段边界到最近浊音帧的时间间隔（ms），取中位数
    gaps_ms: list[float] = []
    n = burst_mask.size
    i = 0
    while i < n:
        if burst_mask[i]:
            j = i
            while j < n and burst_mask[j]:
                j += 1
            t_start = float(frame_centers_sec[i])
            t_end = float(frame_centers_sec[j - 1])
            d_start = float(np.min(np.abs(voiced_times - t_start)))
            d_end = float(np.min(np.abs(voiced_times - t_end)))
            gaps_ms.append(min(d_start, d_end) * 1000.0)
            i = j
        else:
            i += 1

    return {
        "aperiodic_high_entropy_ratio": ratio,
        "breath_to_voiced_gap_ms": float(np.median(gaps_ms)) if gaps_ms else float("nan"),
    }


EXTRACTOR_VERSION = "dsp_handcrafted_v1"

CORE_13_FEATURES: tuple[str, ...] = (
    "f0_st_median",
    "f0_st_iqr",
    "f0_st_slope",
    "jitter_local",
    "shimmer_local",
    "hnr_db",
    "f1_median",
    "f2_median",
    "f3_median",
    "alpha_ratio_db",
    "speech_ratio",
    "pause_rate_hz",
    "speaking_rate_proxy",
)


def extract_utterance_features(
    signal: np.ndarray,
    sr: int,
    config: dict[str, Any] | None = None,
    variant_id: str = "16k_full",
    return_spectrogram: bool = False,
) -> dict[str, Any]:
    """串联双通路预处理、三路采样率变体、VAD、YIN、微扰/HNR、LPC 与 HTK MFCC，输出 39 维主特征 + 审计列。"""
    cfg = config or {}
    audio_cfg = cfg.get("audio", {})
    vad_cfg = cfg.get("vad", {})
    feat_cfg = cfg.get("features", {})

    target_sr = int(audio_cfg.get("target_sr", 16000))
    pre_emph_coeff = float(audio_cfg.get("pre_emphasis", 0.97))
    frame_ms = float(audio_cfg.get("frame_ms", 25.0))
    hop_ms = float(audio_cfg.get("hop_ms", 10.0))
    pitch_frame_ms = float(audio_cfg.get("pitch_frame_ms", 60.0))
    lp_pass = float(audio_cfg.get("lowpass_cutoff_hz", 3500.0))
    lp_stop = float(audio_cfg.get("lowpass_stopband_hz", 4000.0))

    # 1. 满幅质控（在重采样前的原始波形上测量削波与电平）
    _, _, qc = prepare_dual_branches(signal, pre_emphasis_coeff=pre_emph_coeff)
    n_mfcc = int(feat_cfg.get("n_mfcc", 13))
    n_mels = int(feat_cfg.get("n_mels", 64))
    expected_analysis_sr = (target_sr // 2) if variant_id == "8k_lp35" else target_sr

    if not qc["is_valid"]:
        empty: dict[str, Any] = {
            "variant_id": variant_id,
            "analysis_sr": int(expected_analysis_sr),
            "extractor_version": EXTRACTOR_VERSION,
            "valid_frames": 0,
            "speech_frames": 0,
            "voiced_frames": 0,
            "valid_cycles": 0,
            "valid_cycle_pairs": 0,
            "voiced_ms": 0.0,
            "formant_valid_ratio": 0.0,
            "rms_dbfs": qc["rms_dbfs"],
            "clip_ratio": qc["clip_ratio"],
            "feature_status": qc["status"],
        }
        for col in CORE_13_FEATURES:
            empty[col] = 0.0 if col == "speech_ratio" else float("nan")
        for c in range(1, n_mfcc + 1):
            empty[f"mfcc_{c}_mean"] = float("nan")
            empty[f"mfcc_{c}_std"] = float("nan")
        for col in (
            "f0_mean", "f0_std", "f0_min", "f0_max", "f0_slope",
            "f1_mean", "f1_std", "f2_mean", "f2_std", "f3_mean", "f3_std",
            "pause_count", "pause_mean_ms", "pause_max_ms",
            "spectral_centroid_mean", "spectral_rolloff_mean",
            "aperiodic_high_entropy_ratio", "breath_to_voiced_gap_ms",
            "f1_detect_rate", "f2_detect_rate", "f3_detect_rate",
        ):
            empty[col] = 0 if col == "pause_count" else float("nan")
        if return_spectrogram:
            empty["log_mel_matrix"] = np.zeros((n_mels, 0), dtype=np.float64)
        return empty

    # 2. 三路采样率变体与双通路分流
    sig_var, analysis_sr = apply_sampling_variant(
        signal,
        sr=sr,
        variant_id=variant_id,
        target_sr=target_sr,
        passband_hz=lp_pass,
        stopband_hz=lp_stop,
    )
    src_branch, vt_branch, _ = prepare_dual_branches(sig_var, pre_emphasis_coeff=pre_emph_coeff)

    # 3. 25 ms 双通路分帧
    m25_src = frame_signal_with_meta(src_branch, sr=analysis_sr, frame_ms=frame_ms, hop_ms=hop_ms)
    m25_vt = frame_signal_with_meta(vt_branch, sr=analysis_sr, frame_ms=frame_ms, hop_ms=hop_ms)

    # 4. 能量 + 谱熵双门限 VAD
    vad_res = vad_segment(
        m25_src["frames"],
        sr=analysis_sr,
        hop_ms=hop_ms,
        energy_ratio_low=float(vad_cfg.get("energy_ratio_low", 0.05)),
        energy_ratio_high=float(vad_cfg.get("energy_ratio_high", 0.15)),
        min_speech_ms=float(vad_cfg.get("min_speech_ms", 120.0)),
        min_pause_ms=float(vad_cfg.get("min_pause_ms", 150.0)),
        spectral_entropy_threshold=float(vad_cfg.get("spectral_entropy_threshold", 0.85)),
        noise_floor_dbfs=float(vad_cfg.get("noise_floor_dbfs", -55.0)),
        valid_frame_mask=m25_src["valid_frame_mask"],
        frame_centers_sec=m25_src["frame_centers_sec"],
    )

    f0_min = float(feat_cfg.get("f0_min", 60.0))
    f0_max = float(feat_cfg.get("f0_max", 500.0))
    noise_floor_dbfs = float(vad_cfg.get("noise_floor_dbfs", -55.0))

    # 5. 60 ms YIN 基频 + 脉冲微扰 & Boersma HNR
    yin_res = extract_yin_f0(
        src_branch,
        sr=analysis_sr,
        speech_mask_25ms=vad_res["speech_mask"],
        speech_centers_sec=vad_res["frame_centers_sec"],
        frame_ms=pitch_frame_ms,
        hop_ms=hop_ms,
        f0_min=f0_min,
        f0_max=f0_max,
        noise_floor_dbfs=noise_floor_dbfs,
    )
    pert_res = extract_perturbation_and_hnr(
        src_branch,
        sr=analysis_sr,
        yin_result=yin_res,
        frame_ms=pitch_frame_ms,
        hop_ms=hop_ms,
        f0_min=f0_min,
        f0_max=f0_max,
        clip_ratio=float(qc["clip_ratio"]),
    )

    # 6. 25 ms 对齐浊音掩码 -> Levinson-Durbin LPC 共振峰
    voiced_25ms = (
        _align_mask_by_center(yin_res["voiced_mask"], yin_res["frame_centers_sec"], m25_vt["frame_centers_sec"])
        & vad_res["speech_mask"]
    )
    lpc_map = feat_cfg.get("lpc_order_by_sr", {16000: 18, 8000: 10})
    lpc_order = int(lpc_map.get(analysis_sr, lpc_map.get(str(analysis_sr), 18 if analysis_sr >= 12000 else 10)))
    max_passband = lp_pass if variant_id in {"16k_lp35", "8k_lp35"} else float(feat_cfg.get("mel_fmax_full_hz", 7600.0))

    win_vt = apply_window(m25_vt["frames"], window_type=str(audio_cfg.get("window", "hamming")))
    lpc_res = extract_lpc_formants(
        win_vt,
        sr=analysis_sr,
        speech_mask=vad_res["speech_mask"],
        voiced_mask=voiced_25ms,
        lpc_order=lpc_order,
        already_windowed=True,
        max_passband_hz=max_passband,
    )

    # 7. Alpha Ratio + 手写 HTK MFCC + Log-Mel 谱图
    n_fft_map = audio_cfg.get("n_fft_by_sr", {16000: 512, 8000: 256})
    n_fft = int(n_fft_map.get(analysis_sr, n_fft_map.get(str(analysis_sr), 512 if analysis_sr >= 12000 else 256)))
    mel_fmin = float(feat_cfg.get("mel_fmin_hz", 50.0))
    mel_fmax = (
        float(feat_cfg.get("mel_fmax_lp35_hz", 3500.0))
        if variant_id in {"16k_lp35", "8k_lp35"}
        else float(feat_cfg.get("mel_fmax_full_hz", 7600.0))
    )
    spec_res = extract_spectral_mfcc(
        win_vt,
        sr=analysis_sr,
        n_mels=n_mels,
        n_mfcc=n_mfcc,
        include_deltas=bool(feat_cfg.get("include_deltas", False)),
        speech_mask=vad_res["speech_mask"],
        unpreemph_frames=m25_src["frames"],
        already_windowed=True,
        n_fft=n_fft,
        fmin=mel_fmin,
        fmax=mel_fmax,
    )

    # 8. 呼吸消融 R2 非周期高熵代理特征
    p_peak_25 = _frame_periodic_peak(m25_src["frames"], sr=analysis_sr, f0_min=f0_min, f0_max=f0_max)
    breath_res = extract_breath_proxies(
        energy=vad_res["energy"],
        spectral_entropy=vad_res["spectral_entropy"],
        periodic_peak=p_peak_25,
        valid_mask=m25_src["valid_frame_mask"],
        voiced_25ms=voiced_25ms,
        frame_centers_sec=m25_src["frame_centers_sec"],
        hop_ms=hop_ms,
        noise_floor_dbfs=noise_floor_dbfs,
    )

    # 状态原因码汇总
    status_flags: list[str] = []
    if vad_res["feature_status"] != "ok":
        status_flags.append(vad_res["feature_status"])
    elif yin_res["voiced_frames"] == 0:
        status_flags.append("no_voiced_frames")
    else:
        if pert_res["valid_cycle_pairs"] < 10:
            status_flags.append("insufficient_cycles_lt10")
        if float(qc["clip_ratio"]) > 0.001:
            status_flags.append("clipped_gt_0.1pct")
    feature_status = "ok" if not status_flags else ";".join(status_flags)

    out: dict[str, Any] = {
        # 溯源与审计列
        "variant_id": variant_id,
        "analysis_sr": analysis_sr,
        "extractor_version": EXTRACTOR_VERSION,
        "valid_frames": vad_res["valid_frames"],
        "speech_frames": vad_res["speech_frames"],
        "voiced_frames": yin_res["voiced_frames"],
        "valid_cycles": pert_res["valid_cycles"],
        "valid_cycle_pairs": pert_res["valid_cycle_pairs"],
        "voiced_ms": yin_res["voiced_ms"],
        "formant_valid_ratio": lpc_res["formant_valid_ratio"],
        "rms_dbfs": float(qc["rms_dbfs"]),
        "clip_ratio": float(qc["clip_ratio"]),
        "feature_status": feature_status,
        # 13 维核心物理特征 (core_13)
        "f0_st_median": yin_res["f0_st_median"],
        "f0_st_iqr": yin_res["f0_st_iqr"],
        "f0_st_slope": yin_res["f0_st_slope"],
        "jitter_local": pert_res["jitter_local"],
        "shimmer_local": pert_res["shimmer_local"],
        "hnr_db": pert_res["hnr_db"],
        "f1_median": lpc_res["f1_median"],
        "f2_median": lpc_res["f2_median"],
        "f3_median": lpc_res["f3_median"],
        "alpha_ratio_db": spec_res["alpha_ratio_db"],
        "speech_ratio": vad_res["speech_ratio"],
        "pause_rate_hz": vad_res["pause_rate_hz"],
        "speaking_rate_proxy": vad_res["speaking_rate_proxy"],
        # 兼容扩展列
        "f0_mean": yin_res["f0_mean"],
        "f0_std": yin_res["f0_std"],
        "f0_min": yin_res["f0_min"],
        "f0_max": yin_res["f0_max"],
        "f0_slope": yin_res["f0_slope"],
        "f1_mean": lpc_res["f1_mean"],
        "f1_std": lpc_res["f1_std"],
        "f2_mean": lpc_res["f2_mean"],
        "f2_std": lpc_res["f2_std"],
        "f3_mean": lpc_res["f3_mean"],
        "f3_std": lpc_res["f3_std"],
        "pause_count": vad_res["pause_count"],
        "pause_mean_ms": vad_res["pause_mean_ms"],
        "pause_max_ms": vad_res["pause_max_ms"],
        "spectral_centroid_mean": spec_res["spectral_centroid_mean"],
        "spectral_rolloff_mean": spec_res["spectral_rolloff_mean"],
        "f1_detect_rate": lpc_res["f1_detect_rate"],
        "f2_detect_rate": lpc_res["f2_detect_rate"],
        "f3_detect_rate": lpc_res["f3_detect_rate"],
        # 呼吸消融 R2 代理列
        "aperiodic_high_entropy_ratio": breath_res["aperiodic_high_entropy_ratio"],
        "breath_to_voiced_gap_ms": breath_res["breath_to_voiced_gap_ms"],
    }
    for c in range(1, n_mfcc + 1):
        out[f"mfcc_{c}_mean"] = spec_res[f"mfcc_{c}_mean"]
        out[f"mfcc_{c}_std"] = spec_res[f"mfcc_{c}_std"]

    if return_spectrogram:
        out["log_mel_matrix"] = spec_res["log_mel_matrix"]
    return out
