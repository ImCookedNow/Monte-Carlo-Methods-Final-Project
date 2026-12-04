"""环境自检：核心依赖可用，基础计算能复现理论结果。"""

import math
import os

import matplotlib

matplotlib.use("Agg")  # 无界面后端，必须先于 pyplot 导入

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy
from matplotlib import font_manager

from src.mfmc import config


def test_core_packages_importable():
    for mod in (np, pd, scipy, matplotlib, pytest):
        assert mod.__version__


def test_parquet_roundtrip(tmp_path):
    correct = np.random.default_rng(0).integers(0, 2, 1000)
    df = pd.DataFrame({"question_id": np.arange(1000), "correct": correct})
    path = tmp_path / "truth_table.parquet"
    df.to_parquet(path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), df)


def test_simple_random_sampling_without_replacement_matches_theory():
    """E1a 的最小版本：SRS（无放回）的经验方差应等于 S^2 (1/n - 1/N)。"""
    rng = config.make_rng()
    N, n, R = 10_000, 400, 20_000
    pop = (rng.random(N) < 0.7).astype(np.float64)
    theta, S2 = pop.mean(), pop.var(ddof=1)

    estimates = np.empty(R)
    chunk = 2_000
    for start in range(0, R, chunk):  # 分块，避免一次生成 R×N 的随机数
        keys = rng.random((chunk, N))
        idx = keys.argpartition(n, axis=1)[:, :n]
        estimates[start : start + chunk] = pop[idx].mean(axis=1)

    theory = S2 * (1 / n - 1 / N)
    assert abs(estimates.var(ddof=1) / theory - 1) < 0.03
    assert abs(estimates.mean() - theta) < 4 * math.sqrt(theory / R)


def test_matplotlib_renders_chinese_text(tmp_path):
    if not any("Microsoft YaHei" in f.name for f in font_manager.fontManager.ttflist):
        pytest.skip("未安装 Microsoft YaHei 字体")
    config.setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, -1])
    ax.set_title("环境自检：中文标题与负号")
    path = tmp_path / "smoke.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    assert path.stat().st_size > 1000


def test_project_dirs_exist_and_are_writable():
    for d in config.ensure_dirs():
        assert d.is_dir()
        assert os.access(d, os.W_OK)
