"""Supplementary runs for the presentation (not part of the team's original E0-E7 outputs).

    python scripts/presentation_supplement.py        (run from the repository root)

S1  Confidence-based stratification (K=8) where the HELPER decides the split, for all four helpers.
S2  Difference/regression estimator whose coefficient is estimated from the sample itself (no 14B oracle).
S3  The S1 design for other helper-target pairs: do cached scores also help when the target changes?
S4  Helper cost pay-back: number of repeated evaluations needed to recover the full-bank helper cost.

Costs are parameter-count ratios (14B run = 1). They are estimates, not measured GPU time or money.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "mfmc").exists())
OUT = ROOT / "results" / "metrics"
R, K, SEED = 10_000, 8, 20261224
BUDGETS = (100, 200, 400, 800, 1600, 3200)
PARAMS = {"qwen2.5-0.5b": 0.5, "qwen2.5-1.5b": 1.5, "qwen2.5-3b": 3.1, "qwen2.5-7b": 7.6, "qwen2.5-14b": 14.8}

t = pd.read_parquet(ROOT / "data" / "truth_table.parquet")
order = t[t.model == "qwen2.5-14b"].sort_values(["subject", "doc_id"], kind="stable")["question_id"]
Y = {m: d.set_index("question_id").loc[order, "correct"].to_numpy(float) for m, d in t.groupby("model")}
P = {m: d.set_index("question_id").loc[order, "p_correct"].to_numpy(float) for m, d in t.groupby("model")}
N = len(order)


def split(n, w, minimum=2):
    raw = w / w.sum() * (n - minimum * K)
    out = np.floor(raw).astype(int)
    out[np.argsort(raw - out)[::-1][: n - minimum * K - out.sum()]] += 1
    return out + minimum


def metrics(est, se, y, n):
    s2, var = y.var(ddof=1), est.var(ddof=1)
    n_eq = 1 / (var / s2 + 1 / N)
    return dict(bias=est.mean() - y.mean(), rmse=math.sqrt(np.mean((est - y.mean()) ** 2)),
                coverage=np.mean(np.abs(est - y.mean()) <= 1.96 * se),
                vrr=s2 * (1 / n - 1 / N) / var, n_eq=n_eq)


def stratified(helper, target, n, rng):
    y, g = Y[target], P[helper]
    groups = np.array_split(np.argsort(g, kind="stable"), K)
    size = np.array([len(i) for i in groups]); W = size / N
    right = np.array([int(y[i].sum()) for i in groups])
    conf = np.array([g[i].mean() for i in groups])
    n_h = split(n, W * np.sqrt(conf * (1 - conf)))
    mean = rng.hypergeometric(right, size - right, n_h, size=(R, K)) / n_h
    var_h = mean * (1 - mean) * n_h / (n_h - 1)
    se = np.sqrt((W**2 * var_h * (1 / n_h - 1 / size)).sum(1))
    exact = np.sum(W**2 * np.array([y[i].var(ddof=1) for i in groups]) * (1 / n_h - 1 / size))
    return metrics(mean @ W, se, y, n) | {"vrr_exact": y.var(ddof=1) * (1 / n - 1 / N) / exact}


rng = np.random.default_rng(SEED)
s1 = pd.DataFrame([dict(helper=h, target="qwen2.5-14b", budget=n, **stratified(h, "qwen2.5-14b", n, rng))
                   for h in PARAMS if h != "qwen2.5-14b" for n in BUDGETS])
s1.to_csv(OUT / "supp_s1_confidence_strata.csv", index=False)

rows = []
y = Y["qwen2.5-14b"]
for h in ("qwen2.5-3b", "qwen2.5-7b"):
    g = P[h]
    for n in BUDGETS:
        est, se = np.empty(R), np.empty(R)
        for j in range(R):
            i = rng.choice(N, n, replace=False)
            gc, yc = g[i] - g[i].mean(), y[i] - y[i].mean()
            b = gc @ yc / (gc @ gc)
            est[j] = y[i].mean() + b * (g.mean() - g[i].mean())
            se[j] = math.sqrt(((yc - b * gc) @ (yc - b * gc)) / (n - 2) * (1 / n - 1 / N))
        rows.append(dict(helper=h, budget=n, **metrics(est, se, y, n)))
s2 = pd.DataFrame(rows); s2.to_csv(OUT / "supp_s2_regression_estimated_beta.csv", index=False)

pairs = [("qwen2.5-0.5b", "qwen2.5-7b"), ("qwen2.5-1.5b", "qwen2.5-7b"), ("qwen2.5-3b", "qwen2.5-7b"),
         ("qwen2.5-0.5b", "qwen2.5-3b"), ("qwen2.5-1.5b", "qwen2.5-3b")]
s3 = pd.DataFrame([dict(helper=h, target=q, budget=800, r=PARAMS[h] / PARAMS[q], **stratified(h, q, 800, rng)) for h, q in pairs])
s3.to_csv(OUT / "supp_s3_other_targets.csv", index=False)

# S4: pay-back computed from the S1 results
rows = []
for _, d in s1.iterrows():
    F = N * PARAMS[d.helper] / PARAMS["qwen2.5-14b"]
    saved = d.n_eq - d.budget
    rows.append(dict(helper=d.helper, budget=d.budget, helper_cost=F, n_eq=d.n_eq, saved_per_eval=saved,
                     payback=F / saved, payback_evals=math.ceil(F / saved)))
s4 = pd.DataFrame(rows); s4.to_csv(OUT / "supp_s4_payback.csv", index=False)
pd.set_option("display.width", 200)
for d in (s1, s2, s3, s4): print(d.round(4).to_string(index=False), "\n")
