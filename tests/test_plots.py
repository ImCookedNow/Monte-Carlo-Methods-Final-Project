"""计划内图表的冒烟测试（目前只有 F1.1）。"""

import matplotlib

matplotlib.use("Agg")  # 无界面后端，必须先于 pyplot 导入

import numpy as np

from src.mfmc import plots, simulate
from src.mfmc.population import make_synthetic


def test_plot_f1_1(tmp_path):
    pop = make_synthetic(np.random.default_rng(9), N=800)
    records = simulate.run_srs(pop, "H", budgets=(50, 200), R=300)
    out = tmp_path / "f1_1.png"
    assert plots.plot_f1_1(records, out) == out
    assert out.stat().st_size > 10_000  # 不是一张空图
