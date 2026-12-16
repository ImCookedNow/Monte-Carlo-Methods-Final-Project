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


def predictor_stats(y, g) -> dict[str, float]:
    """Population variance of y (ddof=0), of g, and their correlation rho (oracle, uses full y)."""
    y, g = _as_1d(y, "y"), _as_1d(g, "g")
    if y.shape != g.shape:
        raise ValueError("y and g must have the same shape")
    vy, vg = float(y.var(ddof=0)), float(g.var(ddof=0))
    rho = float(np.mean((y - y.mean()) * (g - g.mean())) / np.sqrt(vy * vg)) if vy > 0 and vg > 0 else 0.0
    return {"pop_var_y": vy, "pop_var_g": vg, "rho_y_g": rho}


def mfmc_two_fidelity_variance(pop_var_y: float, rho: float, budget: float, cost_ratio: float,
                               n_bank: int, accounting: str = "strict") -> dict[str, float]:
    """Reference variance of two-fidelity MFMC (optimal alpha, oracle rho), i.i.d. draws.

    Target cost 1, cheap cost w = cost_ratio. Peherstorfer-Willcox-Gunzburger allocation:
    r = sqrt(rho^2 / (w (1 - rho^2))), m1 = B / (1 + w r), m2 = r m1, with
    Var = s^2/m1 - (1/m1 - 1/m2) rho^2 s^2.
    If m2 would exceed the bank (or cheap calls are free, 'amortized'), the cheap model is
    run on the whole bank, its mean is known exactly and Var = s^2 (1 - rho^2) / m1.
    This is a THEORY curve for comparison only; A's simulated MFMC should replace it.
    """
    if accounting not in ("strict", "amortized"):
        raise ValueError("accounting must be 'strict' or 'amortized'")
    s2, r2, w = float(pop_var_y), min(float(rho) ** 2, 1.0 - 1e-12), float(cost_ratio)
    full_bank = accounting == "amortized" or w <= 0
    if not full_bank:
        r = np.sqrt(r2 / (w * (1.0 - r2))) if r2 > 0 else 1.0
        r = max(r, 1.0)  # nested samples: m2 >= m1
        m1 = budget / (1.0 + w * r)
        m2 = r * m1
        if m2 >= n_bank:
            full_bank = True
    if full_bank:
        m1 = budget - (w * n_bank if accounting == "strict" else 0.0)
        m2 = float(n_bank)
        if m1 < 1:
            return {"m1": float(m1), "m2": m2, "var": float("nan"), "feasible": False}
        return {"m1": float(m1), "m2": m2, "var": s2 * (1.0 - r2) / m1, "feasible": True}
    if m1 < 1:
        return {"m1": float(m1), "m2": float(m2), "var": float("nan"), "feasible": False}
    var = s2 / m1 - (1.0 / m1 - 1.0 / m2) * r2 * s2
    return {"m1": float(m1), "m2": float(m2), "var": float(var), "feasible": True}
