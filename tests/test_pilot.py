"""E4 两阶段流程的测试。"""

import numpy as np
import pandas as pd
import pytest

from src.mfmc import pilot
from src.mfmc.e3_e5 import _ols_beta, rho_z
from src.mfmc.population import make_synthetic


def test_pilot_fit_recovers_population_values():
    """pilot 很大时，pilot 的估计量应当逼近总体值（ρ 是与 p_L 的，不是与 Y_L 的）。"""
    pop = make_synthetic(np.random.default_rng(0), N=50_000)
    y, z = pop.y("H"), pop.p("L")
    fit = pilot.PilotFit(z, y, 0.05)
    assert fit.beta == pytest.approx(_ols_beta(z, y)[0], abs=1e-9)
    assert fit.rho == pytest.approx(rho_z(z, y), abs=1e-9)
    assert fit.S_H2 == pytest.approx(pop.s2("H"), abs=1e-9)
    # 残差均方 ≈ 总体残差方差
    e = y - y.mean() - fit.beta * (z - z.mean())
    assert fit.S_e2 == pytest.approx(e @ e / (len(y) - 2), abs=1e-9)


def test_pilot_beta_hat_bias_shrinks_with_pilot_size():
    """β̂ 是比率估计量 cov̂/vâr，有 O(1/n_pilot) 的偏差：pilot 加倍偏差应当缩小。

    用两档 pilot 规模验证偏差的衰减方向，而不是要求无偏。
    """
    rng = np.random.default_rng(1)
    pop = make_synthetic(rng, N=40_000)
    y, z = pop.y("H"), pop.p("L")
    beta_true = _ols_beta(z, y)[0]

    def bias_at(n_pilot, reps=1500):
        est = np.empty(reps)
        for i in range(reps):
            idx = rng.choice(pop.N, size=n_pilot, replace=False)
            est[i] = pilot.PilotFit(z[idx], y[idx], 0.05).beta
        return abs(est.mean() - beta_true)

    b_small, b_large = bias_at(50), bias_at(400)
    assert b_large < b_small  # O(1/n)：大 pilot 的偏差更小
    assert b_large < 0.02 * abs(beta_true) + 0.01  # n_pilot=400 时已经很小


def test_pilot_fit_constant_covariate():
    """pilot 上协变量是常数时 β̂ 不可估：退化为 β=0、Var(β̂)=∞，不会被选中。"""
    fit = pilot.PilotFit(np.ones(30), np.r_[np.ones(20), np.zeros(10)].astype(float), 0.05)
    assert fit.beta == 0.0 and np.isinf(fit.var_beta)


def test_variance_hat_includes_beta_uncertainty():
    pop = make_synthetic(np.random.default_rng(2), N=20_000)
    y, z = pop.y("H"), pop.p("L")
    fit = pilot.PilotFit(z[:60], y[:60], 0.05)
    n, m = 500, 2000
    plug = pilot.predicted_var(fit, n, m, pop.N)
    full = pilot.variance_hat(fit, n, m, pop.N)
    assert full > plug  # 多了 β̂ 的不确定性项
    assert full - plug == pytest.approx(fit.S_Z2 * (1 / n - 1 / m) * fit.var_beta)


def test_two_stage_unbiased_and_within_budget():
    pop = make_synthetic(np.random.default_rng(3), N=30_000)
    cand = [("p_L:L", pop.p("L"), 0.05)]
    df = pilot.run_two_stage(pop, "H", cand, 100, budgets=(1600,), R=4000, seed=5)
    assert df["fallback"].mean() < 0.1  # ρ≈0.56、r=0.05 时基本都达标
    ok = df[df["fallback"] == 0]
    assert abs(ok["theta_hat"].mean() - pop.theta("H")) < 4 * ok["theta_hat"].std() / np.sqrt(len(ok))
    assert (df["cost"] <= 1600 + 1e-9).all()
    # pilot 与主阶段不重叠 → 主阶段的样本量不超过 N − n_pilot
    assert (ok["m"] <= pop.N - 100).all()


def test_two_stage_falls_back_when_nothing_is_worthwhile():
    """真实成本比下（τ̂ ≥ 1）所有候选都不达标 → 退回 SRS。"""
    pop = make_synthetic(np.random.default_rng(4), N=10_000)
    cand = [("Y_L:L", pop.y("L"), 0.5)]  # r=0.5、ρ≈0.5 → τ 远大于 1
    df = pilot.run_two_stage(pop, "H", cand, 100, budgets=(800,), R=500, seed=6)
    assert (df["fallback"] == 1).all() and (df["choice"] == "srs").all()
    assert (df["m"] == 0).all()
    # 退回后预算仍然用满（扣掉 pilot 费用）
    assert (df["cost"] <= 800).all() and df["cost"].iloc[0] == pytest.approx(800 - 100 * 1.5)


def test_two_stage_pilot_charge():
    pop = make_synthetic(np.random.default_rng(5), N=20_000)
    cand = [("p_L:L", pop.p("L"), 0.05)]
    charged = pilot.run_two_stage(pop, "H", cand, 200, budgets=(1600,), R=300, seed=7)
    free = pilot.run_two_stage(pop, "H", cand, 200, budgets=(1600,), R=300, seed=7, charge_pilot=False)
    # 计入 pilot 费用时主阶段预算更少，样本量更小
    assert charged["n"].mean() < free["n"].mean()
    assert charged["cost"].max() <= 1600 + 1e-9


def test_two_stage_coverage_close_to_nominal():
    """带上 β̂ 的不确定性项后，95% 区间的覆盖率应当接近 95%。"""
    pop = make_synthetic(np.random.default_rng(6), N=40_000)
    cand = [("p_L:L", pop.p("L"), 0.02)]
    df = pilot.run_two_stage(pop, "H", cand, 30, budgets=(800,), R=6000, seed=8)  # 最小的 pilot
    theta = pop.theta("H")
    cover = ((df["ci_low"] <= theta) & (theta <= df["ci_high"])).mean()
    assert 0.92 < cover < 0.98, cover


def test_build_pool_variants(monkeypatch):
    pop = make_synthetic(np.random.default_rng(7), N=1000)
    monkeypatch.setattr(pilot, "load_models", lambda: {
        "H": {"n_params": 14.8}, "L": {"n_params": 3.1},
    })
    for pool, expect in (("one", 1), ("binary", 1), ("cont", 1)):
        cand = pilot.build_pool(pop, "H", pool)
        assert len(cand) == expect
        assert cand[0][0].startswith({"one": "Y_L", "binary": "Y_L", "cont": "p_L"}[pool])
    with pytest.raises(ValueError):
        pilot.build_pool(pop, "H", "nope")


def test_table_t4_1():
    rec = pd.DataFrame({
        "method": ["two_stage"] * 6,
        "config": ["npilot=30,binary,r=0.05,charged"] * 3 + ["npilot=50,binary,r=0.05,charged"] * 3,
        "choice": ["Y_L:L", "Y_L:L", "srs", "Y_L:L", "srs", "srs"],
    })
    t = pilot.table_t4_1(rec)
    assert t.loc[("binary", 30), "Y_L:L"] == pytest.approx(2 / 3)
    assert t.loc[("binary", 50), "srs"] == pytest.approx(2 / 3)
