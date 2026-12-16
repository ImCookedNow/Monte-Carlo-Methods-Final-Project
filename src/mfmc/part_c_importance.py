"""Part C, E5: residual importance sampling.

    theta_hat = mean(g) + (1/n) sum_j (Y_{X_j} - g_{X_j}) / (N q_{X_j}),
    X_j ~ q i.i.d. with replacement,
    q_i = (1 - eps) a_i / sum(a) + eps / N,  a_i = sqrt(g_i (1 - g_i)).

Unbiased for fixed g and q. The estimator only sees target outcomes through an
`observe(indices)` accessor, never the full target array. Oracle variance lives
in part_c_oracle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Z95 = 1.959963984540054


def _check_predictor(g) -> np.ndarray:
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 1:
        raise ValueError("g must be one-dimensional")
    if g.size == 0:
        raise ValueError("g must not be empty (empty question bank)")
    if not np.all(np.isfinite(g)):
        raise ValueError("g contains NaN or inf")
    if np.any(g < 0) or np.any(g > 1):
        raise ValueError("g must lie in [0, 1]")
    return g


def importance_probabilities(g, epsilon: float) -> np.ndarray:
    """Defensive-mixture proposal q. All entries > 0 when epsilon > 0."""
    g = _check_predictor(g)
    if not (0.0 < epsilon <= 1.0):
        raise ValueError("epsilon must be in (0, 1]")
    N = g.size
    a = np.sqrt(g * (1.0 - g))
    s = a.sum()
    if s <= 0:
        q = np.full(N, 1.0 / N)
    else:
        q = (1.0 - epsilon) * a / s + epsilon / N
    return q / q.sum()


def draw_indices(q, n: int, rng: np.random.Generator, reps: int | None = None) -> np.ndarray:
    """Draw n indices i.i.d. from q with replacement. Shape (n,) or (reps, n)."""
    q = np.asarray(q, dtype=np.float64)
    if n <= 0:
        raise ValueError("n must be positive")
    if q.ndim != 1 or q.size == 0 or np.any(q <= 0) or not np.isclose(q.sum(), 1.0):
        raise ValueError("q must be a positive probability vector")
    cdf = np.cumsum(q)
    cdf[-1] = 1.0
    shape = (n,) if reps is None else (reps, n)
    idx = np.searchsorted(cdf, rng.random(shape), side="right")
    return np.minimum(idx, q.size - 1)


def ess(w) -> np.ndarray:
    """Kish effective sample size along the last axis: (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=np.float64)
    return w.sum(axis=-1) ** 2 / np.sum(w * w, axis=-1)


def estimate_from_sample(g, q, idx, y_sampled) -> dict[str, np.ndarray]:
    """Residual IS estimate from drawn indices and their observed target outcomes.

    Works on a single sample (shape (n,)) or a batch of replicates (reps, n).
    Returns theta_hat, var_hat (ddof=1, NaN if n < 2), ci_low, ci_high, ess.
    """
    g = _check_predictor(g)
    q = np.asarray(q, dtype=np.float64)
    idx = np.asarray(idx)
    y_sampled = np.asarray(y_sampled, dtype=np.float64)
    if q.shape != g.shape:
        raise ValueError("g and q must have the same shape")
    if y_sampled.shape != idx.shape:
        raise ValueError("y_sampled must match idx in shape")
    n = idx.shape[-1]
    N = g.size
    w = 1.0 / (N * q[idx])
    z = (y_sampled - g[idx]) * w
    theta = g.mean() + z.mean(axis=-1)
    if n >= 2:
        var = z.var(axis=-1, ddof=1) / n
    else:
        var = np.full(np.shape(theta), np.nan)
    half = Z95 * np.sqrt(var)
    return {"theta_hat": theta, "var_hat": var, "ci_low": theta - half, "ci_high": theta + half, "ess": ess(w)}


@dataclass(frozen=True)
class ISResult:
    theta_hat: float
    var_hat: float
    ci_low: float
    ci_high: float
    ess: float
    n: int
    indices: np.ndarray


def residual_is(
    g, q, n: int, rng: np.random.Generator, observe: Callable[[np.ndarray], np.ndarray]
) -> ISResult:
    """One deployable run: draw, call observe(idx) once for the target labels, estimate."""
    g = _check_predictor(g)
    q = np.asarray(q, dtype=np.float64)
    if q.shape != g.shape:
        raise ValueError("g and q must have the same shape")
    idx = draw_indices(q, n, rng)
    y = np.asarray(observe(idx), dtype=np.float64)
    out = estimate_from_sample(g, q, idx, y)
    return ISResult(
        float(out["theta_hat"]), float(out["var_hat"]), float(out["ci_low"]), float(out["ci_high"]),
        float(out["ess"]), int(n), idx,
    )
