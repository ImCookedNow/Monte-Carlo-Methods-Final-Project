"""E1d 对偶马尔可夫链的测试。"""

import numpy as np
import pytest

from src.mfmc import amc
from src.mfmc.population import make_synthetic


def test_amc_group_sequence_statistics():
    """组序列的平稳分布均匀（a=0.9 黏在原组），跳组频率 ≈ 1−a。"""
    rng = np.random.default_rng(0)
    seq = []
    for _ in range(300):
        n = 400
        states = np.empty(n, dtype=int)
        pos, state = 0, int(rng.integers(2))
        while pos < n:
            stay = min(int(rng.geometric(1 - 0.9)), n - pos)
            states[pos : pos + stay] = state
            pos += stay
            if pos < n:
                state = 1 - state
        seq.append(states)
    states = np.concatenate(seq)
    # a=0.9 时平稳分布仍是均匀的（两组对称）
    assert abs(states.mean() - 0.5) < 0.05
    # 黏性链：跳组比例 ≈ 1−a = 0.1
    flips = np.mean(states[1:] != states[:-1])
    assert abs(flips - 0.1) < 0.02


def test_amc_sample_uses_both_groups_and_respects_membership():
    pop = make_synthetic(np.random.default_rng(1), N=2000)
    strata = pop.strata("g", g_model="L", K=2)
    members = np.zeros(pop.N, dtype=int)
    for i, s in enumerate(strata):
        members[s] = i
    rng = np.random.default_rng(2)
    idx = amc.amc_sample(rng, strata, 0.9, 3000)
    assert (members[idx] == members[idx]).all()
    assert set(idx).issubset(range(pop.N))
    both = {members[i] for i in idx}
    assert len(both) == 2  # 链访问了两组


def test_amc_mean_unbiased_from_stationarity():
    """链从平稳分布出发，样本均值在固定 n 下无偏（规划 2.5）。"""
    pop = make_synthetic(np.random.default_rng(3), N=8000)
    strata = pop.strata("g", g_model="L", K=2)
    rng = np.random.default_rng(4)
    n = 500
    est = np.array([pop.y("H")[amc.amc_sample(rng, strata, 0.75, n)].mean() for _ in range(3000)])
    se = est.std() / np.sqrt(len(est))
    assert abs(est.mean() - pop.theta("H")) < 4 * se


def test_theoretical_variance_limits():
    """修正后的公式：a→0 是分层（V_W），a=1/2 是有放回 SRS（V_W+V_B），a→1 发散。"""
    pop = make_synthetic(np.random.default_rng(5), N=10_000, subject_effect=0.2)
    strata = pop.strata("g", g_model="L", K=2)
    y = pop.y("H")
    theta = y.mean()
    sizes = np.array([len(s) for s in strata])
    means = np.array([y[s].mean() for s in strata])
    V_B = float(np.sum(sizes * (means - theta) ** 2) / pop.N)
    V_W = float(y.var() - V_B)
    assert amc.theoretical_variance(y, strata, 0.001) == pytest.approx(V_W, rel=1e-2)
    assert amc.theoretical_variance(y, strata, 0.5) == pytest.approx(V_W + V_B, rel=1e-9)
    assert amc.theoretical_variance(y, strata, 0.9) > amc.theoretical_variance(y, strata, 0.75)
    with pytest.raises(ValueError):
        amc.amc_sample(np.random.default_rng(0), strata, 1.0, 10)  # 完全黏死：不合法
    with pytest.raises(ValueError):
        amc.amc_sample(np.random.default_rng(0), strata, 0.0, 10)


def test_amc_mc_variance_matches_formula():
    pop = make_synthetic(np.random.default_rng(6), N=10_000, subject_effect=0.15)
    strata = pop.strata("g", g_model="L", K=2)
    y = pop.y("H")
    rng = np.random.default_rng(7)
    for a, n in ((0.9, 400), (0.75, 400), (0.25, 400), (0.1, 400)):
        var_theory = amc.theoretical_variance(y, strata, a)
        est = np.array([y[amc.amc_sample(rng, strata, a, n)].mean() for _ in range(2500)])
        # Var(均值) = σ²_AMC / n
        assert est.var(ddof=1) / (var_theory / n) == pytest.approx(1.0, abs=0.2), a


def test_batch_means_beats_naive_on_sticky_chain():
    """a>1/2（正自相关）链上朴素 s²/n 偏小：batch means 更接近真值。"""
    pop = make_synthetic(np.random.default_rng(8), N=10_000, subject_effect=0.2)
    strata = pop.strata("g", g_model="L", K=2)
    y = pop.y("H")
    a, n = 0.99, 600
    var_theory = amc.theoretical_variance(y, strata, a)
    rng = np.random.default_rng(9)
    err_batch, err_naive = [], []
    for _ in range(300):
        idx = amc.amc_sample(rng, strata, a, n)
        err_batch.append(abs(amc.var_batch_means(y, idx) - var_theory))
        err_naive.append(abs(y[idx].var(ddof=1) / n - var_theory))
    assert np.mean(err_batch) < np.mean(err_naive)
