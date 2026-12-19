"""抽样设计：只抽题目索引，不做任何估计（规划 3.1–3.3 的设计部分）。

importance 和 antithetic_mc（E5、E1d）以后再加，接口保持"进来随机数，
出去题目索引"。
"""

from __future__ import annotations

import numpy as np


def srs(rng: np.random.Generator, N: int, n: int) -> np.ndarray:
    """一次重复的无放回简单随机样本，返回 (n,) 题目索引。"""
    if not 0 < n <= N:
        raise ValueError(f"需要 0 < n ≤ N，得到 n={n}、N={N}")
    return rng.choice(N, size=n, replace=False)


def nested_mfmc(rng: np.random.Generator, N: int, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """MFMC 的嵌套设计（规划 3.3）：无放回抽 m 题，再从中无放回抽 n 题子集。

    返回 (s_n, s_m)，s_n ⊂ s_m。
    """
    if not 0 < n <= m <= N:
        raise ValueError(f"需要 0 < n ≤ m ≤ N，得到 n={n}、m={m}、N={N}")
    s_m = rng.choice(N, size=m, replace=False)
    inner = rng.choice(m, size=n, replace=False)
    return s_m[inner], s_m


def stratified(rng: np.random.Generator, strata: list[np.ndarray], n_h: np.ndarray) -> list[np.ndarray]:
    """一次重复的分层抽样：每层内无放回，返回每层的题目索引列表。"""
    n_h = np.asarray(n_h, dtype=int)
    if (n_h < 1).any():
        raise ValueError("每层至少要抽 1 题（分配时先保底再取整）")
    for s, k in zip(strata, n_h):
        if k > len(s):
            raise ValueError(f"层的容量 {len(s)} 小于分配的 {k}")
    return [rng.choice(s, size=int(k), replace=False) for s, k in zip(strata, n_h)]


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """按 weights 的比例把 total 个名额用最大余数法取整分配。

    total=0 是合法输入（全部拿保底）；保底 1 个由调用方负责（allocate_*）。
    """
    weights = np.asarray(weights, dtype=float)
    if total < 0:
        raise ValueError(f"名额 {total} 不能是负数")
    quota = total * weights / weights.sum()
    alloc = np.floor(quota).astype(int)
    leftover = total - alloc.sum()
    # 余数大的先拿走剩下的名额；同余数时按下标，保证可复现。
    order = np.argsort(-(quota - alloc), kind="stable")
    alloc[order[:leftover]] += 1
    return alloc


def allocate_proportional(N_h: np.ndarray, n: int) -> np.ndarray:
    """比例分配（规划 3.2、E1b）：先给每层保底 1 个，其余按 N_h 比例取整。

    保底是必要的：纯最大余数法可能给很小的层 0 个名额，层均值就没有定义。
    """
    N_h = np.asarray(N_h, dtype=int)
    if n < N_h.size:
        raise ValueError(f"预算 n={n} 少于层数 {N_h.size}，应改用更粗的分层")
    return largest_remainder(N_h, n - N_h.size) + 1


def allocate_neyman(N_h: np.ndarray, S_h: np.ndarray, n: int) -> np.ndarray:
    """Neyman 分配 n_h ∝ N_h·S_h（规划 3.2），同样保底 1 个。

    S_h 用真值时是 E1c 的上限口径；所有层的 S_h 都是 0 时退回比例分配。
    """
    N_h = np.asarray(N_h, dtype=int)
    if n < N_h.size:
        raise ValueError(f"预算 n={n} 少于层数 {N_h.size}，应改用更粗的分层")
    w = N_h * np.asarray(S_h, dtype=float)
    if w.sum() <= 0:
        w = N_h.astype(float)
    return largest_remainder(w, n - N_h.size) + 1


def allocate_mfmc(B: float, c_H: float, c_L: float, rho: float, N: int) -> tuple[int, int]:
    """预算 B 下 MFMC 的 oracle 分配（规划 3.3c 的两个公式）。

        n* = (B/c_H)·√(1−ρ²)/τ,  m* = (B/c_H)·(|ρ|/τ)·√(c_H/c_L),  τ = √(1−ρ²)+|ρ|√r

    返回取整后的 (n, m)，满足 n ≤ m、c_H·n + c_L·m ≤ B。

    两个容易混淆的阈值：
    - 嵌套设计可行 ⟺ m* ≥ n* ⟺ ρ² > r/(1+r)。不满足时约束 s_n ⊂ s_m 下无解，
      返回 (0, 0) 表示不可行。
    - MFMC 优于全高保真 ⟺ τ < 1 ⟺ ρ² > 4r/(1+r)²（规划 3.3d）。
    两者之间（r/(1+r) < ρ² ≤ 4r/(1+r)²）嵌套设计可行但 VRR < 1：这正是 E2
    要模拟出来的"τ ≥ 1 一侧 VRR 小于 1"，所以本函数只按前一个阈值判不可行，
    不按 τ——不要在这里替实验者决定值不值得。

    m* 超过题库时封顶 N，余下预算回头加给 n。ρ=0 时校正项无用，返回 (⌊B/c_H⌋, 0)。
    """
    a = abs(float(rho))
    if a < 1e-12:
        return int(B // c_H), 0
    if a >= 1 - 1e-12:
        return 0, 0  # |ρ|=1 时公式奇异；正解是差分估计量（m=N），不在这里做
    tau = np.sqrt(1 - a**2) + a * np.sqrt(c_L / c_H)
    n_star = (B / c_H) * np.sqrt(1 - a**2) / tau
    m_star = (B / c_H) * (a / tau) * np.sqrt(c_H / c_L)
    n, m = int(n_star), int(m_star)
    if n < 1 or m < n:  # 嵌套设计不可行，或预算太小取整后不可行
        return 0, 0
    if m >= N:
        m = N
        n = int((B - c_L * m) / c_H)
    return n, m
