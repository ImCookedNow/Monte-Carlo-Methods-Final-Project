"""Part C: oracle (theory) helpers.

These functions use the FULL target outcome array y. They are reference values
for validating estimators only and must never be called from a deployable
estimator. Keep them separate from part_c_importance / part_c_antithetic.
"""

from __future__ import annotations

import numpy as np


def _as_1d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a non-empty finite 1-D array")
    return a


def srs_variance_wr(y, n: int) -> float:
    """Var of the sample mean for n i.i.d. uniform draws with replacement."""
    y = _as_1d(y, "y")
    return float(y.var(ddof=0) / n)


def srs_variance_wor(y, n: int) -> float:
    """Var of the SRS mean without replacement: S^2 (1/n - 1/N), S^2 with ddof=1."""
    y = _as_1d(y, "y")
    N = y.size
    n = min(int(n), N)
    if N < 2:
        return 0.0
    return float(y.var(ddof=1) * (1.0 / n - 1.0 / N))


def is_variance(y, g, q, n: int) -> float:
    """Exact variance of the residual IS estimator for fixed g, q and n draws."""
    y, g, q = _as_1d(y, "y"), _as_1d(g, "g"), _as_1d(q, "q")
    if not (y.shape == g.shape == q.shape):
        raise ValueError("y, g, q must have the same shape")
    N = y.size
    r = y - g
    second = np.sum(r**2 / q) / N**2
    mean_r = r.mean()
    v = (second - mean_r**2) / n
    if -1e-15 < v < 0:  # round-off only (e.g. g == y)
        v = 0.0
    if v < 0:
        raise ArithmeticError(f"negative IS variance {v}")
    return float(v)


def amc_group_stats(y, groups) -> dict[str, float]:
    """Group means, within variance V_W and between variance V_B for two equal groups."""
    y = _as_1d(y, "y")
    g0, g1 = (np.asarray(g, dtype=np.int64) for g in groups)
    if g0.size != g1.size or g0.size == 0:
        raise ValueError("AMC theory needs two equal-size, non-empty groups")
    y0, y1 = y[g0], y[g1]
    mu0, mu1 = y0.mean(), y1.mean()
    vw = (y0.var(ddof=0) + y1.var(ddof=0)) / 2.0
    vb = (mu0 - mu1) ** 2 / 4.0
    return {"mu0": float(mu0), "mu1": float(mu1), "V_W": float(vw), "V_B": float(vb)}


def amc_variance_asymptotic(y, groups, a: float, n: int) -> float:
    """(V_W + (1-a) V_B / a) / n."""
    s = amc_group_stats(y, groups)
    return float((s["V_W"] + (1.0 - a) * s["V_B"] / a) / n)


def amc_variance_finite(y, groups, a: float, n: int) -> float:
    """Exact finite-n variance with a stationary (uniform) initial group.

    (V_W + V_B + 2 V_B sum_{k=1}^{n-1} (1 - k/n) (1-2a)^k) / n
    """
    s = amc_group_stats(y, groups)
    rho = 1.0 - 2.0 * a
    k = np.arange(1, n)
    tail = float(np.sum((1.0 - k / n) * rho**k)) if n > 1 else 0.0
    v = (s["V_W"] + s["V_B"] + 2.0 * s["V_B"] * tail) / n
    if v < 0 and v > -1e-15:  # round-off only
        v = 0.0
    if v < 0:
        raise ArithmeticError(f"negative AMC variance {v}")
    return float(v)
