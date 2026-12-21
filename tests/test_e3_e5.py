"""E3（任意协变量的控制变量）与 E5（残差重要性抽样）的测试。"""

import numpy as np
import pandas as pd
import pytest

from src.mfmc import e3_e5, simulate
from src.mfmc.e3_e5 import (apply_calibration, build_covariates, fit_calibration, make_proposal,
                            oracle_calibration, rho_z, run_cv, run_difference, run_is, theta_hat_cv,
                            var_cv_oracle, _ols_beta)
from src.mfmc.population import make_synthetic


# ---------- 校准 ----------


def test_calibration_recovers_known_curve():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 200_000)
    a_true, b_true = -0.7, 2.3
    y = (rng.random(200_000) < apply_calibration(p, a_true, b_true)).astype(float)
    a, b = fit_calibration(p, y)
    assert a == pytest.approx(a_true, abs=0.05)
    assert b == pytest.approx(b_true, abs=0.08)


def test_calibration_handles_degenerate_pilot():
    # pilot 全对 / 全错时不崩，返回有限值
    a, b = fit_calibration(np.array([0.3, 0.6, 0.9]), np.ones(3))
    assert np.isfinite(a) and b == 0.0
    g = apply_calibration(np.array([0.2, 0.5, 0.8]), a, b)
    assert np.allclose(g, g[0])  # 常数协变量


def test_calibrated_g_correlation_close_to_raw():
    """logistic 校准是单调的非线性变换：Pearson 相关会变一点，但不会变差很多，
    且排序完全不变（Spearman 恒等）。"""
    pop = make_synthetic(np.random.default_rng(1), N=20_000)
    y, p = pop.y("H"), pop.p("L")
    a, b = oracle_calibration(p, y)
    g = apply_calibration(p, a, b)
    assert rho_z(g, y) == pytest.approx(rho_z(p, y), abs=0.08)
    # 单调：校准不改变题目之间的排序
    assert (np.argsort(g, kind="stable") == np.argsort(p, kind="stable")).all() or b < 0


# ---------- 任意协变量的估计量 ----------


def test_cv_variance_formula_matches_binary_mfmc():
    """二值 Y_L 时，通用的 var_cv_oracle 必须等于规划 3.3b 的公式。"""
    pop = make_synthetic(np.random.default_rng(2), N=5000)
    y, z = pop.y("H"), pop.y("L")
    beta = _ols_beta(z, y)
    rho, S_H2 = pop.rho("H", "L"), pop.s2("H")
    n, m = 600, 1500
    generic = var_cv_oracle(y, z, beta, n, m, pop.N)
    plan = S_H2 * ((1 - rho**2) / n + rho**2 / m - 1 / pop.N)
    assert generic == pytest.approx(plan, rel=1e-10)


def test_cv_unbiased_and_variance_matches_simulation():
    pop = make_synthetic(np.random.default_rng(3), N=30_000)
    y, z = pop.y("H"), pop.p("L")  # 连续协变量
    beta = _ols_beta(z, y)
    n, m = 700, 2500
    var_theory = var_cv_oracle(y, z, beta, n, m, pop.N)
    rng = np.random.default_rng(7)
    thetas = np.empty(4000)
    for rep in range(4000):
        s_m = rng.choice(pop.N, size=m, replace=False)
        s_n = s_m[rng.choice(m, size=n, replace=False)]
        thetas[rep] = theta_hat_cv(y, z, s_n, s_m, beta)
    assert abs(thetas.mean() - pop.theta("H")) < 4 * np.sqrt(var_theory / 4000)
    assert thetas.var(ddof=1) / var_theory == pytest.approx(1.0, abs=0.08)


def test_vector_covariate_beats_single_components():
    pop = make_synthetic(np.random.default_rng(4), N=20_000)
    y = pop.y("H")
    vec = np.column_stack([pop.y("L"), pop.p("L")])
    assert rho_z(vec, y) >= max(rho_z(pop.y("L"), y), rho_z(pop.p("L"), y)) - 1e-9
    beta = _ols_beta(vec, y)
    assert beta.shape == (2,)


def test_difference_estimator_amortized_beats_srs():
    pop = make_synthetic(np.random.default_rng(5), N=8000)
    cov = {"z": pop.p("L")}
    df = run_difference(pop, "H", "p_L:L", cov, c_L=0.05, budgets=(800,), R=3000, seed=1)
    amort = df[df["config"].str.endswith("amortized")]
    strict = df[df["config"].str.endswith("strict")]
    assert (amort["n"] == 800).all() and (amort["cost"] == 800).all()
    assert (strict["n"] == 400).all()  # 先付全量 g 的费用：800 − 0.05×8000 = 400
    assert strict["cost"].iloc[0] == pytest.approx(400 + 0.05 * 8000)
    # 严格口径 n 更小，方差更大
    assert strict["theta_hat"].var() > amort["theta_hat"].var()
    # 差分估计量的 VRR 约为 1/(1−ρ²)
    rho = rho_z(pop.p("L"), pop.y("H"))
    srs_var = pop.s2("H") * (1 / 800 - 1 / pop.N)
    assert srs_var / amort["theta_hat"].var() == pytest.approx(1 / (1 - rho**2), rel=0.08)


def test_run_cv_is_reproducible():
    """种子必须与进程无关：Python 内置 hash 做不到，这里用稳定哈希。"""
    pop = make_synthetic(np.random.default_rng(6), N=3000)
    cov = {"z": pop.p("L")}
    a = run_cv(pop, "H", "p_L:L", cov, r=0.05, budgets=(400,), R=100, seed=3)
    b = run_cv(pop, "H", "p_L:L", cov, r=0.05, budgets=(400,), R=100, seed=3)
    assert np.array_equal(a["theta_hat"].to_numpy(), b["theta_hat"].to_numpy())


def test_build_covariates_catalogue(monkeypatch):
    pop = make_synthetic(np.random.default_rng(7), N=2000)
    monkeypatch.setattr(e3_e5, "load_models", lambda: {
        "H": {"n_params": 14.8}, "L": {"n_params": 3.1},
    })
    covs = build_covariates(pop, "H")
    assert {"Y_L:L", "p_L:L", "pbar:all", "pbar:strong", "cal:L", "vec:L"} == set(covs)
    assert all(cov["z"].shape[0] == pop.N for cov in covs.values())
    assert covs["vec:L"]["z"].shape == (pop.N, 2)
    assert covs["pbar:all"]["aux"] == "L"


# ---------- E5：残差重要性抽样 ----------


def test_proposal_properties():
    g = np.array([0.1, 0.5, 0.9, 0.5])
    q = make_proposal(g, 0.1, 4)
    assert q.sum() == pytest.approx(1.0)
    assert (q > 0).all()  # 支撑完整
    assert 1.0 / (4 * q).max() <= 1 / 0.1 + 1e-9  # 权重上界 1/ε
    assert np.allclose(make_proposal(g, 1.0, 4), 0.25)  # ε=1 即均匀
    # 最不确定的题目（g≈0.5）被抽中的概率最高
    assert q[1] > q[0]


def test_is_unbiased_and_variance_matches_formula():
    pop = make_synthetic(np.random.default_rng(8), N=5000)
    y, g = pop.y("H"), pop.p("L")
    q = make_proposal(g, 0.2, pop.N)
    n = 600
    var_one = np.sum((y - g) ** 2 / q) / pop.N**2 - (y.mean() - g.mean()) ** 2
    rng = np.random.default_rng(9)
    thetas = np.empty(4000)
    for rep in range(4000):
        idx = rng.choice(pop.N, size=n, replace=True, p=q)
        w = 1 / (pop.N * q[idx])
        thetas[rep] = g.mean() + np.mean((y[idx] - g[idx]) * w)
    assert abs(thetas.mean() - pop.theta("H")) < 4 * np.sqrt(var_one / n / 4000)
    assert thetas.var(ddof=1) / (var_one / n) == pytest.approx(1.0, abs=0.08)


def test_is_uniform_is_unweighted_difference():
    """ε=1（均匀 q）时，IS 估计量是 β=1 的差分估计量 ḡ + mean(Y−g)。"""
    pop = make_synthetic(np.random.default_rng(10), N=6000)
    y, g = pop.y("H"), pop.p("L")
    n = 500
    # IS 的解析方差
    var_is = (np.sum((y - g) ** 2 / (1 / pop.N)) / pop.N**2 - (y.mean() - g.mean()) ** 2) / n
    # 简化：Σ(Y−g)²/N²·N = Σ(Y−g)²/N；减去均值平方后就是 (Y−g) 的总体方差
    d = y - g
    assert var_is == pytest.approx(d.var(ddof=0) / n, rel=1e-9)


def test_run_is_strict_infeasible_when_budget_small():
    pop = make_synthetic(np.random.default_rng(11), N=5000)
    # 全量 g 的费用 = 0.5 × 5000 = 2500 > 400，严格口径不可行
    df = run_is(pop, "H", pop.p("L"), "p_L:L", c_L=0.5, epsilon=0.1, budgets=(400,), R=50, seed=1)
    assert df["config"].str.endswith("amortized").all()
    df = run_is(pop, "H", pop.p("L"), "p_L:L", c_L=0.5, epsilon=0.1, budgets=(3000,), R=50, seed=1)
    assert set(df["config"].str.split(",").str[-1]) == {"amortized", "strict"}
    strict = df[df["config"].str.endswith("strict")]
    assert (strict["n"] == 500).all()  # 3000 − 0.5×5000 = 500
    assert strict["cost"].iloc[0] == pytest.approx(500 + 2500)


def test_run_is_records_ess():
    pop = make_synthetic(np.random.default_rng(12), N=3000)
    # 全量 g 的费用 = 0.5 × 3000 = 1500 > 400，严格口径不可行，只剩摊销一种
    df = run_is(pop, "H", pop.p("L"), "p_L:L", c_L=0.5, epsilon=1.0, budgets=(400,), R=20, seed=1)
    # 均匀 proposal 下每次抽样的权重相同，有效样本量就是 n
    ess = df["choice"].str.extract(r"ess=(\d+)")[0].astype(int)
    assert (ess == 400).all()
