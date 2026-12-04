"""项目级的路径、随机种子和环境变量。

脚本和测试都先导入本模块，再导入 transformers、datasets 等重量级库，
这样缓存目录和镜像设置会在它们读取环境变量之前生效。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
REPORT_DIR = ROOT / "report"
CACHE_DIR = ROOT / "cache"

DEFAULT_SEED = 20261202

CN_FONT = "Microsoft YaHei"


def _default_env(name: str, value: str | Path) -> None:
    """设置环境变量的默认值；用户已经设置的值不覆盖。"""
    os.environ.setdefault(name, str(value))


# C 盘剩余空间很少，模型权重和编译缓存都放到项目所在的 E 盘。
_default_env("HF_HOME", CACHE_DIR / "huggingface")
# huggingface.co 直连超时，默认走镜像。
_default_env("HF_ENDPOINT", "https://hf-mirror.com")
_default_env("TORCH_HOME", CACHE_DIR / "torch")
_default_env("TRITON_CACHE_DIR", CACHE_DIR / "triton")


def ensure_dirs() -> list[Path]:
    """创建项目的标准目录，返回这些目录。"""
    dirs = [RAW_DIR, FIGURES_DIR, METRICS_DIR, REPORT_DIR]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def make_rng(seed: int = DEFAULT_SEED) -> np.Generator:
    return np.random.default_rng(seed)


def setup_matplotlib() -> None:
    """让 matplotlib 正常显示中文和负号。在画图前调用一次。"""
    import matplotlib

    matplotlib.rcParams["font.sans-serif"] = [CN_FONT, "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
