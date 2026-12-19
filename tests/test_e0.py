"""E0 总体描述的测试：每个量都对解析答案。"""

import numpy as np
import pandas as pd
import pytest

from src.mfmc import e0
from src.mfmc.population import Population, make_synthetic


def test_rho_max_examples_from_plan():
    # 规划 3.3e 的两个例子：p_H=0.8
    assert e0.rho_max(0.5, 0.8) == pytest.approx(0.5, abs=1e-12)
    assert e0.rho_max(0.7, 0.8) == pytest.approx(0.76, abs=0.01)
    # p_L = p_H 时上限是 1
    assert e0.rho_max(0.8, 0.8) == pytest.approx(1.0)


def test_r_star_matches_threshold_table():
    # 规划 3.3d 的阈值表：给定 r，需要 ρ² > 4r/(1+r)²，等价于 r < r*(ρ)
    for r in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
        rho_needed = np.sqrt(4 * r / (1 + r) ** 2)
        assert e0.r_star(rho_needed) == pytest.approx(r, rel=1e-6)
        assert e0.tau_of(rho_needed * 1.001, r) < 1  # 略高于阈值就可行
        assert e0.tau_of(rho_needed * 0.999, r) > 1  # 略低于就不可行


def test_variance_decomposition_adds_up():
    rng = np.random.default_rng(4)
    pop = make_synthetic(rng, N=5000, subject_effect=0.2)
    v_b, v_w = e0.variance_decomposition(pop.y("H"), pop.strata("subject"))
    assert v_b > 0  # 有学科效应
    assert v_b + v_w == pytest.approx(pop.y("H").var(), abs=1e-12)
    # 单层：组间方差为 0
    v_b0, v_w0 = e0.variance_decomposition(pop.y("H"), [np.arange(pop.N)])
    assert v_b0 == pytest.approx(0.0, abs=1e-12)


def test_r2_of_matches_corr_squared_for_single_regressor():
    rng = np.random.default_rng(5)
    x, y = rng.random(500), rng.random(500)
    assert e0.r2_of(y, x[:, None]) == pytest.approx(np.corrcoef(x, y)[0, 1] ** 2)
    # 完美拟合
    assert e0.r2_of(3 * x + 1, x[:, None]) == pytest.approx(1.0)


def test_tables_run_on_synthetic(tmp_path, monkeypatch):
    rng = np.random.default_rng(6)
    pop = make_synthetic(rng, N=3000, subject_effect=0.15)
    monkeypatch.setattr(e0, "load_models", lambda: {
        "H": {"n_params": 14.8}, "L": {"n_params": 0.5},
    })
    tables = e0.run_e0(pop, "H", out_dir=tmp_path, fig_dir=tmp_path)
    assert list(tables) == ["models", "correlations", "variance_decomposition", "feasibility"]
    for name in tables:
        assert (tmp_path / f"e0_{name}.csv").exists()
    assert (tmp_path / "f0_1.png").stat().st_size > 10_000
    corr = tables["correlations"].iloc[0]
    # 合成总体加了学科效应后题目级相关会被稀释（见 make_synthetic 的说明），
    # 但必须仍然不超过二值相关性上限
    assert 0.45 < corr["rho_binary"] < 0.65
    assert corr["rho_binary"] <= corr["rho_max"] + 1e-9
    feas = tables["feasibility"]
    assert (feas["feasible"] == (feas["tau"] < 1)).all()
    assert feas["is_true_cost"].sum() == 2  # 两个协变量各一行真实成本比
    # 真实成本比 0.5/14.8 ≈ 0.034，ρ≈0.5–0.6 时 r* ≈ 0.08–0.12，可行
    assert feas[feas["is_true_cost"]]["feasible"].all()
