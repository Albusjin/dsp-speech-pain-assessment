"""全局配置加载与随机种子控制工具。"""

from pathlib import Path
import random
from typing import Any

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


def set_seed(seed: int = 42) -> None:
    """固定 Python 与 NumPy 随机种子以确保实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
