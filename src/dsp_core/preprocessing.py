"""基于 NumPy 与 SciPy 基础原语的语音 DSP 预处理核心算子（双通路 + 三路采样率变体）。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import wave

import numpy as np
from scipy import signal as sp_signal


def remove_dc_and_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """去直流偏置并将波形幅值归一化到 [-1, 1]（保留以兼容既有单测）。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    centered = x - np.mean(x)
    peak = np.max(np.abs(centered))
    if peak < eps:
        return np.zeros_like(centered)
    return centered / peak


def remove_dc(signal: np.ndarray) -> np.ndarray:
    """仅去除直流偏置，不做峰值归一化，保留真实绝对响度动态。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    return x - float(np.mean(x))


def load_wav_pcm16_fullscale(path: str | Path) -> tuple[np.ndarray, int]:
    """按 16-bit PCM 满幅基准（除以 32768.0）读取单声道 WAV，返回 (float64[-1, 1), sr)。"""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2:
        raise ValueError(f"当前满幅读取仅支持 16-bit PCM，收到位深 {sw * 8}-bit：{wav_path}")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    return samples / 32768.0, int(sr)


def measure_signal_qc(
    signal_fullscale: np.ndarray,
    clip_threshold: float = 32767.0 / 32768.0,
) -> dict[str, Any]:
    """在原始满幅波形上测量直流偏置、有效电平、峰值电平与削波占比。"""
    x = np.asarray(signal_fullscale, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        return {
            "dc_offset": float("nan"),
            "rms_dbfs": float("nan"),
            "peak_dbfs": float("nan"),
            "clip_ratio": float("nan"),
            "is_valid": False,
            "status": "empty_or_bad_shape",
        }
    if not np.all(np.isfinite(x)):
        return {
            "dc_offset": float("nan"),
            "rms_dbfs": float("nan"),
            "peak_dbfs": float("nan"),
            "clip_ratio": float("nan"),
            "is_valid": False,
            "status": "invalid_nonfinite",
        }

    dc_offset = float(np.mean(x))
    centered = x - dc_offset
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(centered ** 2)))
    rms_dbfs = float(20.0 * math.log10(max(rms, 1e-12)))
    peak_dbfs = float(20.0 * math.log10(max(peak, 1e-12)))
    clip_ratio = float(np.mean(np.abs(x) >= clip_threshold))

    if float(np.max(x) - np.min(x)) <= 1e-12:
        return {
            "dc_offset": dc_offset,
            "rms_dbfs": rms_dbfs,
            "peak_dbfs": peak_dbfs,
            "clip_ratio": clip_ratio,
            "is_valid": False,
            "status": "all_zero_or_constant",
        }

    return {
        "dc_offset": dc_offset,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "clip_ratio": clip_ratio,
        "is_valid": True,
        "status": "ok",
    }


def pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """一阶高通预加重滤波器 H(z) = 1 - coeff * z^(-1)，在连续波形上施加。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    if not 0.0 <= coeff < 1.0:
        raise ValueError(f"预加重系数必须在 [0, 1) 范围内：{coeff}")
    emphasized = np.empty_like(x)
    emphasized[0] = x[0]
    if x.size > 1:
        emphasized[1:] = x[1:] - coeff * x[:-1]
    return emphasized


def prepare_dual_branches(
    signal_fullscale: np.ndarray,
    pre_emphasis_coeff: float = 0.97,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """双通路分流：返回 (去直流声源通路, 连续预加重声道通路, 满幅质控字典)。"""
    qc = measure_signal_qc(signal_fullscale)
    x = np.asarray(signal_fullscale, dtype=np.float64)
    if not qc["is_valid"]:
        zeros = np.zeros_like(x, dtype=np.float64) if x.ndim == 1 else np.zeros(0, dtype=np.float64)
        return zeros, zeros, qc
    source_branch = remove_dc(x)
    vocal_tract_branch = pre_emphasis(source_branch, coeff=pre_emphasis_coeff)
    return source_branch, vocal_tract_branch, qc


def design_lowpass_fir(
    sr: int,
    passband_hz: float = 3500.0,
    stopband_hz: float = 4000.0,
    stopband_atten_db: float = 65.0,
) -> np.ndarray:
    """设计固定奇数阶线性相位 Kaiser 窗低通 FIR 滤波器（阻带衰减 > 60 dB）。"""
    if sr <= 0 or not (0.0 < passband_hz < stopband_hz < 0.5 * sr):
        raise ValueError(
            f"低通滤波器参数非法：sr={sr}, passband={passband_hz}, stopband={stopband_hz}"
        )
    nyq = 0.5 * sr
    width = (stopband_hz - passband_hz) / nyq
    numtaps, beta = sp_signal.kaiserord(stopband_atten_db, width)
    if numtaps % 2 == 0:
        numtaps += 1
    cutoff = 0.5 * (passband_hz + stopband_hz) / nyq
    return sp_signal.firwin(numtaps, cutoff, window=("kaiser", beta))


def apply_lowpass_3500hz(
    signal: np.ndarray,
    sr: int,
    passband_hz: float = 3500.0,
    stopband_hz: float = 4000.0,
) -> np.ndarray:
    """对连续波形施加零相位补偿的 3.5 kHz 线性相位 FIR 低通滤波。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    taps = design_lowpass_fir(sr, passband_hz=passband_hz, stopband_hz=stopband_hz)
    # mode='same' 对奇数阶对称 FIR 精确补偿群延迟 (numtaps - 1) / 2，保证零相位错位
    return sp_signal.fftconvolve(x, taps, mode="same")


def apply_sampling_variant(
    signal: np.ndarray,
    sr: int,
    variant_id: str = "16k_full",
    target_sr: int = 16000,
    passband_hz: float = 3500.0,
    stopband_hz: float = 4000.0,
) -> tuple[np.ndarray, int]:
    """统一从原始波形生成三路对照变体：16k_full / 16k_lp35 / 8k_lp35。"""
    x = np.asarray(signal, dtype=np.float64)
    if sr != target_sr:
        gcd = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // gcd
        down = int(sr) // gcd
        x = sp_signal.resample_poly(x, up, down).astype(np.float64)
        sr = int(target_sr)

    if variant_id == "16k_full":
        return x, sr
    if variant_id == "16k_lp35":
        return apply_lowpass_3500hz(x, sr, passband_hz=passband_hz, stopband_hz=stopband_hz), sr
    if variant_id == "8k_lp35":
        lp = apply_lowpass_3500hz(x, sr, passband_hz=passband_hz, stopband_hz=stopband_hz)
        return lp[::2].copy(), sr // 2
    raise ValueError(f"不支持的采样率变体 variant_id：{variant_id}")


def frame_signal_with_meta(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> dict[str, np.ndarray]:
    """分帧并同步返回真实帧中心时刻（秒）与每帧真实有效未补零样点数。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    if sr <= 0 or frame_ms <= 0.0 or hop_ms <= 0.0:
        raise ValueError("采样率、帧长和帧移必须均为正数。")

    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    hop_len = max(1, int(round(sr * hop_ms / 1000.0)))

    if x.size <= frame_len:
        num_frames = 1
    else:
        num_frames = 1 + int(np.ceil((x.size - frame_len) / hop_len))

    pad_len = (num_frames - 1) * hop_len + frame_len
    padded = np.zeros(pad_len, dtype=np.float64)
    padded[: x.size] = x

    starts = np.arange(num_frames, dtype=np.int64) * hop_len
    indices = np.arange(frame_len, dtype=np.int64)[None, :] + starts[:, None]
    frames = padded[indices]

    valid_samples = np.clip(x.size - starts, 0, frame_len).astype(np.int64)
    frame_centers_sec = (starts + 0.5 * (frame_len - 1)) / float(sr)
    valid_frame_mask = valid_samples > 0

    return {
        "frames": frames,
        "frame_centers_sec": frame_centers_sec,
        "valid_samples_per_frame": valid_samples,
        "valid_frame_mask": valid_frame_mask,
        "frame_len": np.array(frame_len, dtype=np.int64),
        "hop_len": np.array(hop_len, dtype=np.int64),
    }


def frame_signal(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """将一维连续语音切分为等长重叠帧，返回形状 (num_frames, frame_len)。"""
    return frame_signal_with_meta(signal, sr=sr, frame_ms=frame_ms, hop_ms=hop_ms)["frames"]


def apply_window(frames: np.ndarray, window_type: str = "hamming") -> np.ndarray:
    """对分帧矩阵加窗以抑制频谱泄漏。"""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] == 0:
        raise ValueError("frames 必须为二维数组且帧长大于 0。")

    frame_len = f.shape[1]
    kind = window_type.lower()
    if kind == "hamming":
        win = np.hamming(frame_len)
    elif kind in ("hann", "hanning"):
        win = np.hanning(frame_len)
    elif kind in ("rect", "rectangular"):
        win = np.ones(frame_len, dtype=np.float64)
    else:
        raise ValueError(f"不支持的窗函数类型：{window_type}")

    return f * win[None, :]


def short_time_energy(frames: np.ndarray) -> np.ndarray:
    """计算每帧的短时平均能量。"""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] == 0:
        raise ValueError("frames 必须为二维数组且帧长大于 0。")
    return np.mean(f ** 2, axis=1)


def zero_crossing_rate(frames: np.ndarray) -> np.ndarray:
    """计算每帧的短时过零率（取值范围 [0, 1]）。"""
    f = np.asarray(frames, dtype=np.float64)
    if f.ndim != 2 or f.shape[1] < 2:
        raise ValueError("frames 必须为二维数组且帧长至少为 2。")
    signs = f >= 0.0
    crossings = np.abs(np.diff(signs.astype(np.int8), axis=1))
    return np.sum(crossings, axis=1) / float(f.shape[1] - 1)
