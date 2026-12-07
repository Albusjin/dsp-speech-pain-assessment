"""全局配置加载、配置摘要哈希与随机种子控制工具。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping

import numpy as np


def load_config(path: str | Path) -> dict[str, Any]:
    """加载 YAML 配置文件。"""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "缺少 PyYAML 依赖，请先执行 `pip install pyyaml` 或 `pip install -r requirements.txt`。"
        ) from exc

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式无效，期望映射对象：{config_path}")
    return data


def compute_config_hash(config: Mapping[str, Any], length: int = 12) -> str:
    """对配置字典生成确定性 SHA-256 摘要，用于特征分区与实验溯源。"""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:length]


def set_seed(seed: int = 42) -> None:
    """固定 Python、哈希、NumPy 及可选 PyTorch 随机种子以确保实验可复现。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
