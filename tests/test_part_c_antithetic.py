"""Part C: antithetic Markov-chain sampling (E1d) unit tests."""

import numpy as np
import pytest

from src.mfmc import config
from src.mfmc import part_c_antithetic as amc
from src.mfmc import part_c_oracle as oracle


def bank(N=2000, seed=11):
    rng = config.make_rng(seed)
    g = rng.random(N)
    y = (rng.random(N) < 0.2 + 0.7 * g).astype(float)  # strong between-group difference
    return y, g


def test_split_equal_sizes_and_ties_by_id():
    g = np.array([0.5, 0.5, 0.5, 0.5, 0.1, 0.9])
    ids = np.array([5, 4, 3, 2, 1, 0])
    lo, hi = amc.split_by_predictor(g, ids)
    assert lo.size == hi.size == 3
    assert 4 in lo and 5 in hi  # g lowest -> low, g highest -> high
    # among the tied 0.5s, smaller ids (positions 3, 2) go low
    assert set(lo) == {4, 3, 2}


def test_odd_bank_is_rejected_clearly():
    with pytest.raises(ValueError, match="even bank"):
        amc.split_by_predictor(np.linspace(0, 1, 5))


def test_initial_group_uniform_and_marginals_correct():
    y, g = bank()
    groups = amc.split_by_predictor(g)
    _, states = amc.antithetic_indices(groups, 30, 0.9, config.make_rng(1), reps=20000)
    assert states[:, 0].mean() == pytest.approx(0.5, abs=0.015)
    assert states.mean() == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("a", [0.5, 0.75, 0.9, 0.99])
def test_switch_rate_matches_a(a):
    _, g = bank()
    groups = amc.split_by_predictor(g)
    _, states = amc.antithetic_indices(groups, 200, a, config.make_rng(2), reps=500)
    rate = np.mean(states[:, 1:] != states[:, :-1])
    assert rate == pytest.approx(a, abs=0.01)


def test_a_half_gives_independent_groups():
    _, g = bank()
    groups = amc.split_by_predictor(g)
    _, s = amc.antithetic_indices(groups, 100, 0.5, config.make_rng(3), reps=2000)
    corr = np.corrcoef(s[:, :-1].ravel(), s[:, 1:].ravel())[0, 1]
    assert abs(corr) < 0.01


@pytest.mark.parametrize("a", [0.5, 0.9, 0.99])
def test_mean_and_variance_match_finite_theory(a):
    y, g = bank()
    groups = amc.split_by_predictor(g)
    n, R = 100, 20000
    idx, _ = amc.antithetic_indices(groups, n, a, config.make_rng(4), reps=R)
    theta = amc.estimate_from_sample(y[idx])["theta_hat"]
    theory = oracle.amc_variance_finite(y, groups, a, n)
    assert abs(theta.mean() - y.mean()) < 4 * np.sqrt(theory / R)
    assert theta.var(ddof=1) / theory == pytest.approx(1.0, abs=0.05)


def test_asymptotic_formula_and_a_half_equals_srs_wr():
    y, g = bank()
    groups = amc.split_by_predictor(g)
    assert oracle.amc_variance_finite(y, groups, 0.5, 300) == pytest.approx(oracle.srs_variance_wr(y, 300))
    assert oracle.amc_variance_finite(y, groups, 0.9, 5000) == pytest.approx(
        oracle.amc_variance_asymptotic(y, groups, 0.9, 5000), rel=0.01
    )


def test_constant_target_has_zero_variance():
    _, g = bank()
    y = np.ones(g.size)
    groups = amc.split_by_predictor(g)
    idx, _ = amc.antithetic_indices(groups, 50, 0.9, config.make_rng(), reps=10)
    out = amc.estimate_from_sample(y[idx])
    np.testing.assert_allclose(out["theta_hat"], 1.0)
    np.testing.assert_allclose(out["var_naive"], 0.0)
    assert oracle.amc_variance_finite(y, groups, 0.9, 50) == 0.0


def test_batch_means_scaling_and_edge_cases():
    y = config.make_rng(0).random((1, 105))
    v = amc.batch_means_variance(y, 10)  # 10 batches of 10, 5 left over
    used = y[0, :100].reshape(10, 10).mean(axis=1)
    assert v[0] == pytest.approx(used.var(ddof=1) / 10 * 100 / 105)
    assert np.isnan(amc.batch_means_variance(y, 1)[0])
    assert np.isnan(amc.batch_means_variance(y[:, :3], 10)[0])


def test_naive_variance_correct_when_groups_independent():
    y, g = bank()
    groups = amc.split_by_predictor(g)
    idx, _ = amc.antithetic_indices(groups, 400, 0.5, config.make_rng(7), reps=4000)
    out = amc.estimate_from_sample(y[idx], n_batches=(20,))
    # independent case: naive variance estimate is right on average
    theory = oracle.amc_variance_finite(y, groups, 0.5, 400)
    assert out["var_naive"].mean() == pytest.approx(theory, rel=0.05)


def test_reproducible_and_invalid_inputs():
    _, g = bank()
    groups = amc.split_by_predictor(g)
    a1, _ = amc.antithetic_indices(groups, 20, 0.9, config.make_rng(5))
    a2, _ = amc.antithetic_indices(groups, 20, 0.9, config.make_rng(5))
    np.testing.assert_array_equal(a1, a2)
    with pytest.raises(ValueError):
        amc.antithetic_indices(groups, 0, 0.9, config.make_rng())
    with pytest.raises(ValueError):
        amc.antithetic_indices(groups, 10, 0.3, config.make_rng())
    with pytest.raises(ValueError):
        amc.antithetic_indices((groups[0], groups[1][:-1]), 10, 0.9, config.make_rng())
