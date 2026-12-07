"""DSP 声学特征提取接口桩（由成员 A 按 INTERFACE_CONTRACT.md 逐步实现）。"""

from typing import Any

import numpy as np


def vad_segment(
    frames: np.ndarray,
    sr: int,
    hop_ms: float = 10.0,
    energy_ratio_low: float = 0.05,
    energy_ratio_high: float = 0.15,
) -> dict[str, Any]:
    """端点检测（VAD）：分离有效发声帧、静音停顿段与节律指标。

    预期返回字典至少包含：
        - speech_mask: 布尔一维数组（每帧是否为有效语音）
        - speech_ratio: float
        - pause_count: int
        - pause_mean_ms: float
        - pause_max_ms: float
        - speaking_rate_proxy: float
    """
    raise NotImplementedError("待实现：请按 docs/INTERFACE_CONTRACT.md 补全端点检测与节律特征提取。")


def extract_f0_and_perturbation(
    signal: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    f0_min: float = 60.0,
    f0_max: float = 500.0,
) -> dict[str, float]:
    """提取基频 F0 统计量及声源微扰特征。

    预期返回字典包含：
        f0_mean, f0_std, f0_min, f0_max, f0_slope,
        jitter_local, shimmer_local, hnr_db
    """
    raise NotImplementedError("待实现：请补全 F0、Jitter、Shimmer 与 HNR 提取逻辑。")


def extract_lpc_formants(
    frames: np.ndarray,
    sr: int,
    speech_mask: np.ndarray,
    lpc_order: int = 18,
) -> dict[str, float]:
    """基于 LPC 线性预测求根提取前 3 阶共振峰统计量。

    预期返回字典包含：
        f1_mean, f1_std, f2_mean, f2_std, f3_mean, f3_std
    """
    raise NotImplementedError("待实现：请补全 LPC 求根共振峰（F1/F2/F3）提取逻辑。")


def extract_spectral_mfcc(
    frames: np.ndarray,
    sr: int,
    n_mels: int = 64,
    n_mfcc: int = 13,
    include_deltas: bool = True,
) -> dict[str, float]:
    """提取频谱质心、滚降点及 MFCC（含可选一阶/二阶差分）统计特征。"""
    raise NotImplementedError("待实现：请补全频谱与 MFCC 特征提取逻辑。")


def extract_utterance_features(
    signal: np.ndarray,
    sr: int,
    config: dict[str, Any],
) -> dict[str, float]:
    """串联预处理、VAD 与全部声学特征提取，返回单条语音的扁平特征字典。"""
    raise NotImplementedError("待实现：请串联 preprocessing、VAD 与各类特征提取算子。")
