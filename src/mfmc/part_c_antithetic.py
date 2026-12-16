"""Part C, E1d: antithetic Markov-chain sampling (AMC).

The bank is split into two equal halves by a cheap predictor g (ties broken by
question id, never by target outcomes). A two-state chain picks the group:
start uniformly at random, then switch with probability a after each draw.
Within the current group a question is drawn uniformly with replacement.
The estimate is the plain mean of the sampled target outcomes.

Only equal-size groups are supported (MMLU test has N = 14042, even). An odd
bank raises a clear error instead of using a wrongly weighted symmetric chain.
Oracle variance formulas live in part_c_oracle.
"""

from __future__ import annotations

import numpy as np

Z95 = 1.959963984540054


def split_by_predictor(g, question_ids=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (low_group, high_group) index arrays of equal size, split at the median rank of g."""
    g = np.asarray(g, dtype=np.float64)
    if g.ndim != 1 or g.size == 0 or not np.all(np.isfinite(g)):
        raise ValueError("g must be a non-empty finite 1-D array")
    N = g.size
    if N % 2:
        raise ValueError(
            f"AMC with a symmetric chain needs an even bank (got N={N}); "
            "unequal groups are not supported in this implementation"
        )
    ids = np.arange(N) if question_ids is None else np.asarray(question_ids)
    if ids.shape != g.shape:
        raise ValueError("question_ids must match g in shape")
    order = np.lexsort((ids, g))  # primary key g, ties by question id
    return np.sort(order[: N // 2]), np.sort(order[N // 2 :])


def antithetic_indices(groups, n: int, a: float, rng: np.random.Generator, reps: int | None = None):
    """Draw AMC sample indices. Returns (idx, states), each shape (n,) or (reps, n)."""
    g0, g1 = (np.asarray(x, dtype=np.int64) for x in groups)
    if g0.size == 0 or g0.size != g1.size:
        raise ValueError("groups must be non-empty and of equal size")
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.5 <= a < 1.0):
        raise ValueError("switch probability a must be in [0.5, 1)")
    single = reps is None
    R = 1 if single else reps
    start = rng.integers(0, 2, size=(R, 1))
    switches = (rng.random((R, n - 1)) < a).astype(np.int64)
    states = (start + np.concatenate([np.zeros((R, 1), np.int64), np.cumsum(switches, axis=1)], axis=1)) % 2
    pos = rng.integers(0, g0.size, size=(R, n))
    table = np.stack([g0, g1])
    idx = table[states, pos]
    if single:
        return idx[0], states[0]
    return idx, states


def batch_means_variance(y_sampled, n_batches: int) -> np.ndarray:
    """Batch-means estimate of Var(sample mean) along the last axis.

    Uses b = n_batches contiguous batches of size m = n // b; the last n - b*m
    observations are left out of the batch means only. The batch-means variance
    estimates Var(mean of b*m draws); it is rescaled by (b*m)/n to the full n.
    Returns NaN when b < 2 or m < 1.
    """
    y = np.asarray(y_sampled, dtype=np.float64)
    n = y.shape[-1]
    b = int(n_batches)
    m = n // b if b > 0 else 0
    if b < 2 or m < 1:
        return np.full(y.shape[:-1], np.nan)
    used = y[..., : b * m].reshape(*y.shape[:-1], b, m)
    means = used.mean(axis=-1)
    return means.var(axis=-1, ddof=1) / b * (b * m) / n


def estimate_from_sample(y_sampled, n_batches=(10, 20)) -> dict[str, np.ndarray]:
    """AMC mean, naive (i.i.d.) variance and batch-means variances with 95% normal CIs."""
    y = np.asarray(y_sampled, dtype=np.float64)
    n = y.shape[-1]
    theta = y.mean(axis=-1)
    out = {"theta_hat": theta}
    var_naive = y.var(axis=-1, ddof=1) / n if n >= 2 else np.full(theta.shape, np.nan)
    out["var_naive"] = var_naive
    for b in n_batches:
        out[f"var_bm{b}"] = batch_means_variance(y, b)
    return out
