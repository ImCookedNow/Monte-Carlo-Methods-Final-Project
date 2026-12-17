"""估计量及其方差估计（规划 3.1–3.3、6.5）。

约定：进来的是题目索引和总体数组，出去的是点估计与 v̂；不碰随机数。
v̂ 用于每次重复的置信区间 θ̂ ± 1.96√v̂（规划 6.5）。
"""

from __future__ import annotations

import numpy as np


def theta_hat_srs(y: np.ndarray, idx: np.ndarray) -> float:
    """θ̂ = ȳ（规划 3.1）。"""
    return float(y[idx].mean())


def var_hat_srs(y: np.ndarray, idx: np.ndarray, N: int) -> float:
    """v̂ = s²(1/n − 1/N)，s² 是样本方差（规划 3.1、6.5）。"""
    n = idx.size
    if n < 2:
        raise ValueError("n < 2 时样本方差没有定义")
    return float(y[idx].var(ddof=1) * (1.0 / n - 1.0 / N))


def theta_hat_stratified(y: np.ndarray, idx_by_stratum: list[np.ndarray], W_h: np.ndarray) -> float:
    """θ̂ = Σ_h W_h·ȳ_h（规划 3.2）。"""
    return float(sum(w * y[idx].mean() for w, idx in zip(W_h, idx_by_stratum)))


def var_hat_stratified(
    y: np.ndarray, idx_by_stratum: list[np.ndarray], W_h: np.ndarray, N_h: np.ndarray
) -> float:
    """v̂ = Σ_h W_h²·s_h²·(1/n_h − 1/N_h)（规划 3.2）。

    n_h = 1 的层没有样本方差，用层内伯努利模型的 ŝ_h² = ȳ(1−ȳ)·N_h/(N_h−1)
    补上；这样的层只在最小预算下出现、权重很小（E1b）。二元结果下
    ȳ ∈ {0, 1}，这项其实是 0——承认这里会略低估，不在协议里隐藏。
    """
    v = 0.0
    for w, idx, Nh in zip(W_h, idx_by_stratum, N_h):
        n_h = idx.size
        if n_h >= 2:
            s2 = y[idx].var(ddof=1)
        else:
            ybar = float(y[idx].mean())
            s2 = ybar * (1 - ybar) * Nh / (Nh - 1)
        v += w * w * s2 * (1.0 / n_h - 1.0 / Nh)
    return float(v)


def theta_hat_mfmc(
    y_H: np.ndarray, y_L: np.ndarray, s_n: np.ndarray, s_m: np.ndarray, beta: float
) -> float:
    """θ̂ = ȳ_H(n) + β·(ȳ_L(m) − ȳ_L(n))，任意 β 都无偏（规划 3.3）。"""
    return float(y_H[s_n].mean() + beta * (y_L[s_m].mean() - y_L[s_n].mean()))


def var_mfmc_oracle(S_H2: float, rho: float, n: int, m: int, N: int) -> float:
    """oracle 设置的解析方差 S_H²((1−ρ²)/n + ρ²/m − 1/N)（规划 3.3b）。

    E2 里 S_H²、ρ 用全量真值，v̂ 对同一设置的所有重复是同一个数（规划 6.5）。
    """
    return float(S_H2 * ((1.0 - rho**2) / n + rho**2 / m - 1.0 / N))


def var_mfmc_suboptimal(
    S_H2: float, S_L2: float, rho: float, beta: float, beta_star: float, n: int, m: int, N: int
) -> float:
    """β 偏离 β* 时的解析方差（规划 3.3a 的抛物线，E2c 用）。"""
    extra = S_L2 * (1.0 / n - 1.0 / m) * (beta - beta_star) ** 2
    return var_mfmc_oracle(S_H2, rho, n, m, N) + float(extra)
