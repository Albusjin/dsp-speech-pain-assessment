"""基于 NumPy 的语音 DSP 预处理核心算子。"""

import numpy as np


def remove_dc_and_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """去直流偏置并将波形幅值归一化到 [-1, 1]。"""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("输入信号必须为非空一维数组。")
    centered = x - np.mean(x)
    peak = np.max(np.abs(centered))
    if peak < eps:
        return np.zeros_like(centered)
    return centered / peak


def pre_emphasis(signal: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """一阶高通预加重滤波器 H(z) = 1 - coeff * z^(-1)，提升高频共振峰能量。"""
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


def frame_signal(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """将一维连续语音切分为等长重叠帧，返回形状 (num_frames, frame_len)。"""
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

    indices = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * hop_len
    return padded[indices]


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
