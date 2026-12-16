"""Part C: residual importance sampling (E5) unit tests on synthetic banks."""

import numpy as np
import pytest

from src.mfmc import config
from src.mfmc import part_c_importance as imp
from src.mfmc import part_c_oracle as oracle


def bank(N=2000, seed=1):
    rng = config.make_rng(seed)
    g = rng.uniform(0.02, 0.98, N)
    y = (rng.random(N) < g).astype(float)
    return y, g


def test_q_is_probability_and_positive():
    _, g = bank()
    for eps in (0.05, 0.1, 0.2, 0.5, 1.0):
        q = imp.importance_probabilities(g, eps)
        assert q.shape == g.shape
        assert np.isclose(q.sum(), 1.0)
        assert np.all(q > 0)


def test_all_zero_scores_give_uniform():
    g = np.array([0.0, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(imp.importance_probabilities(g, 0.1), 0.25)


def test_epsilon_one_matches_uniform_difference_estimator():
    y, g = bank()
    q = imp.importance_probabilities(g, 1.0)
    np.testing.assert_allclose(q, 1 / g.size)
    idx = imp.draw_indices(q, 300, config.make_rng(5))
    out = imp.estimate_from_sample(g, q, idx, y[idx])
    diff = g.mean() + np.mean(y[idx] - g[idx])
    assert out["theta_hat"] == pytest.approx(diff, abs=1e-12)


def test_perfect_predictor_is_exact_and_constant_target_has_no_variance():
    y, _ = bank()
    g = y.copy()
    q = imp.importance_probabilities(g, 0.1)
    idx = imp.draw_indices(q, 50, config.make_rng(2), reps=20)
    out = imp.estimate_from_sample(g, q, idx, y[idx])
    np.testing.assert_allclose(out["theta_hat"], y.mean(), atol=1e-12)
    np.testing.assert_allclose(out["var_hat"], 0.0, atol=1e-20)
    assert oracle.is_variance(y, g, q, 50) == 0.0


def test_constant_wrong_predictor_still_unbiased():
    y, _ = bank()
    g = np.full(y.size, 0.2)
    q = imp.importance_probabilities(g, 0.1)
    idx = imp.draw_indices(q, 100, config.make_rng(3), reps=20000)
    theta = imp.estimate_from_sample(g, q, idx, y[idx])["theta_hat"]
    se = theta.std(ddof=1) / np.sqrt(theta.size)
    assert abs(theta.mean() - y.mean()) < 4 * se


def test_toy_unequal_q_weighted_unbiased_unweighted_not():
    y = np.array([0.0, 0.0, 1.0, 1.0])
    g = np.full(4, 0.5)
    q = np.array([0.1, 0.1, 0.4, 0.4])
    # exact expectation of one weighted draw: sum_i q_i * (g + (y_i - g)/(N q_i)) = mean(y)
    weighted = sum(q[i] * (g.mean() + (y[i] - g[i]) / (4 * q[i])) for i in range(4))
    unweighted = sum(q[i] * y[i] for i in range(4))
    assert weighted == pytest.approx(y.mean())
    assert unweighted == pytest.approx(0.8) and unweighted != pytest.approx(y.mean())


def test_empirical_variance_matches_exact_formula():
    y, g = bank(N=3000, seed=4)
    q = imp.importance_probabilities(g, 0.1)
    n, R = 200, 20000
    idx = imp.draw_indices(q, n, config.make_rng(6), reps=R)
    out = imp.estimate_from_sample(g, q, idx, y[idx])
    ratio = out["theta_hat"].var(ddof=1) / oracle.is_variance(y, g, q, n)
    assert ratio == pytest.approx(1.0, abs=0.04)  # sd of ratio ~ sqrt(2/R) = 0.01
    cover = np.abs(out["theta_hat"] - y.mean()) <= imp.Z95 * np.sqrt(out["var_hat"])
    assert cover.mean() == pytest.approx(0.95, abs=0.01)
    assert np.mean(out["var_hat"]) == pytest.approx(oracle.is_variance(y, g, q, n), rel=0.03)


def test_ess_bounds():
    w = config.make_rng(0).uniform(0.1, 10, size=(100, 50))
    e = imp.ess(w)
    assert np.all(e >= 1 - 1e-12) and np.all(e <= 50 + 1e-9)
    assert imp.ess(np.ones(50)) == pytest.approx(50)


@pytest.mark.parametrize(
    "g",
    [np.array([]), np.array([0.2, np.nan]), np.array([0.2, 1.5]), np.array([-0.1, 0.5]), np.ones((2, 2)) * 0.5],
)
def test_invalid_predictor_rejected(g):
    with pytest.raises(ValueError):
        imp.importance_probabilities(g, 0.1)


def test_other_invalid_inputs():
    y, g = bank(N=10)
    with pytest.raises(ValueError):
        imp.importance_probabilities(g, 0.0)
    q = imp.importance_probabilities(g, 0.1)
    with pytest.raises(ValueError):
        imp.draw_indices(q, 0, config.make_rng())
    with pytest.raises(ValueError):
        imp.estimate_from_sample(g, q[:-1], np.array([0, 1]), y[[0, 1]])
    with pytest.raises(ValueError):
        imp.estimate_from_sample(g, q, np.array([0, 1]), y[[0, 1, 2]])


def test_n_equal_one_has_nan_variance():
    y, g = bank(N=10)
    q = imp.importance_probabilities(g, 0.5)
    out = imp.estimate_from_sample(g, q, np.array([3]), y[[3]])
    assert np.isnan(out["var_hat"])


def test_reproducible_with_same_seed():
    y, g = bank()
    q = imp.importance_probabilities(g, 0.2)
    a = imp.residual_is(g, q, 100, config.make_rng(9), lambda i: y[i])
    b = imp.residual_is(g, q, 100, config.make_rng(9), lambda i: y[i])
    np.testing.assert_array_equal(a.indices, b.indices)
    assert a.theta_hat == b.theta_hat


def test_no_leakage_estimator_only_sees_sampled_labels():
    y, g = bank()
    q = imp.importance_probabilities(g, 0.2)
    seen = []

    def observe(idx):
        seen.append(np.array(idx))
        return y[idx]

    res = imp.residual_is(g, q, 40, config.make_rng(1), observe)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], res.indices)
    assert seen[0].size == 40
