"""计划内图表的冒烟测试（目前只有 F1.1）。"""

import matplotlib

matplotlib.use("Agg")  # 无界面后端，必须先于 pyplot 导入

import numpy as np
import pandas as pd

from src.mfmc import plots, simulate
from src.mfmc.population import make_synthetic


def test_plot_f1_1(tmp_path):
    pop = make_synthetic(np.random.default_rng(9), N=800)
    records = simulate.run_srs(pop, "H", budgets=(50, 200), R=300)
    out = tmp_path / "f1_1.png"
    assert plots.plot_f1_1(records, out) == out
    assert out.stat().st_size > 10_000  # 不是一张空图


def test_plot_f2(tmp_path, monkeypatch):
    pop = make_synthetic(np.random.default_rng(10), N=1500)
    srs = simulate.run_srs(pop, "H", budgets=(100, 400), R=200, seed=3)
    mfmc = pd.concat([
        simulate.run_mfmc(pop, "H", "L", r=r, budgets=(100, 400), R=200, seed=3) for r in (0.01, 0.1, 0.5)
    ])
    metrics = simulate.summarize(pd.concat([srs, mfmc]), pop, "H", srs_records=srs)

    out1, out2 = tmp_path / "f2_1.png", tmp_path / "f2_2.png"
    assert plots.plot_f2_1(metrics, {"L": pop.rho("H", "L")}, budget=400, N=pop.N, out=out1) == out1
    assert out1.stat().st_size > 10_000
    monkeypatch.setattr(plots, "load_models", lambda: {"L": {"n_params": 0.5}, "qwen2.5-14b": {"n_params": 14.8}})
    assert plots.plot_f2_2(metrics, metrics[metrics["method"] == "srs"], "L", out2) == out2
    assert out2.stat().st_size > 10_000


def test_split_e2():
    df = pd.DataFrame({"method": ["mfmc", "srs"], "config": ["aux=qwen2.5-3b,r=0.05,beta=1.0", "none"]})
    out = plots._split_e2(df)
    assert len(out) == 1 and out["aux"].iloc[0] == "qwen2.5-3b" and out["r"].iloc[0] == 0.05
