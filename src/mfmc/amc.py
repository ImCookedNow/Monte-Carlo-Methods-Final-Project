"""E1d：对偶马尔可夫链抽样（规划 2.5、6.6 E1d，拓展方法 M3）。

按 g（辅助模型的 p_correct）的中位数把题库分成简单、困难两组，链在组指标
上转移（P=[[1−a,a],[a,1−a]]，平稳分布均匀、细致平衡），每步在选中的组内
均匀抽一题。

**对规划 2.5 渐近方差公式的修正**：σ²_AMC = V_W + a/(1−a)·V_B，而不是
V_W + (1−a)/a·V_B。模拟证据：链的自协方差 γ_k = (2a−1)^k·V_B（a>1/2 时为
正——链黏在原组，相邻样本同组），求和即得上式；与经验方差逐点吻合
（a=0.75：公式 0.267、模拟 0.254–0.269）。原式在 a→1 时给出 σ²→V_W，
但黏死的链显然不可能比分层还好；物理上 a→0（每步跳组）才是分层，
a<1/2 是负自相关的"对偶"区域。a→1/2 两个公式一致（都等于有放回 SRS）。

方差估计用 batch means，与朴素的 s²/n 对照（自相关链上朴素估计有偏）。

    python -m src.mfmc.amc e1d --target qwen2.5-14b --g-model qwen2.5-7b
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import DEFAULT_SEED, FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib
from .e3_e5 import _stable_hash
from .population import Population, load_population
from .simulate import BUDGETS, C_H, RECORD_COLUMNS, _record, summarize

A_GRID = (0.1, 0.25, 0.5, 0.75, 0.9)  # a<1/2 是"对偶"（负相关、优于 SRS）的区域


def amc_sample(rng: np.random.Generator, groups: list[np.ndarray], a: float, n: int) -> np.ndarray:
    """走 n 步链，每步在当前组内均匀抽一题；初始组按均匀分布。

    a = 留在原组的概率（转移矩阵 P=[[1−a,a],[a,1−a]]，规划 2.5）。
    0 < a < 1 都合法：a > 1/2 链黏在原组（正自相关，比 SRS 差）；
    a < 1/2 链倾向跳组（负自相关——这才是"对偶"的区域，比 SRS 好）；
    a → 0 退化为按比例的分层抽样，a = 1/2 是有放回 SRS。

    返回抽中的题目索引（有放回）。组序列用几何分布的"停留时长"批量生成。
    """
    if not 0.0 < a < 1.0:
        raise ValueError(f"a 必须在 (0, 1)，得到 {a}")
    K = len(groups)
    sizes = np.array([len(g) for g in groups])
    states = np.empty(n, dtype=int)
    pos = 0
    state = int(rng.integers(K))
    while pos < n:
        stay = min(int(rng.geometric(1 - a)), n - pos)  # 在当前组停留的步数
        states[pos : pos + stay] = state
        pos += stay
        if pos < n:
            state = (state + int(rng.integers(1, K))) % K
    # 组内均匀抽题：每组一次性批量生成
    chosen = np.empty(n, dtype=np.int64)
    for s in np.unique(states):
        mask = states == s
        chosen[mask] = groups[s][rng.integers(sizes[s], size=int(mask.sum()))]
    return chosen


def theta_hat_amc(y: np.ndarray, idx: np.ndarray) -> float:
    return float(y[idx].mean())


def var_batch_means(y: np.ndarray, idx: np.ndarray, n_batches: int = 20) -> float:
    """batch means 方差估计（规划 6.5：AMC 必须用考虑自相关的方法）。

    链长 n 分成 n_batches 批，每批均值算样本方差，σ̂² = 批间方差 / n_batches。
    批数 20（自由度 19）是在"批要大到批间近似独立"与"自由度不能太小"之间的
    折中；即便如此用 1.96 的正态分位数仍会有 1–3% 的欠覆盖（E1d 的实测发现，
    报告里如实呈现）。
    """
    n = len(idx)
    b = n // n_batches
    if b < 2:
        return float("nan")
    means = y[idx[: b * n_batches]].reshape(n_batches, b).mean(axis=1)
    return float(means.var(ddof=1) / n_batches)


def theoretical_variance(y: np.ndarray, strata: list[np.ndarray], a: float) -> float:
    """σ²_AMC = V_W + a/(1−a)·V_B（对规划 2.5 公式的修正，见模块 docstring）。

    规划原式 V_W + (1−a)/a·V_B 把比值写反了：a→1（链黏死在一组）方差应发散
    而不是趋近 V_W；模拟验证修正式与经验方差逐点吻合（a=0.75：公式 0.267、
    模拟 0.254–0.269；a=0.9：公式 0.417、模拟 0.411）。
    """
    N, theta = len(y), y.mean()
    sizes = np.array([len(s) for s in strata])
    means = np.array([y[s].mean() for s in strata])
    V_B = float(np.sum(sizes * (means - theta) ** 2) / N)
    V_W = float(y.var() - V_B)
    return V_W + a / (1 - a) * V_B


def run_amc(
    pop: Population, target: str, g_model: str, a: float, budgets=BUDGETS,
    R: int = 10_000, seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    strata = pop.strata("g", g_model=g_model, K=2)
    y, N = pop.y(target), pop.N
    rows = []
    for b_i, B in enumerate(budgets):
        n = int(B // C_H)
        # σ²_AMC 是"和"的方差；均值要除以 n
        var_theory = theoretical_variance(y, strata, a) / n
        rng = np.random.default_rng([seed, 60, b_i, int(round(a * 100)), _stable_hash(g_model)])
        for rep in range(R):
            idx = amc_sample(rng, strata, a, n)
            th = theta_hat_amc(y, idx)
            v_batch = var_batch_means(y, idx)
            v_naive = float(y[idx].var(ddof=1) / n)
            for vname, v in (("batch", v_batch), ("naive", v_naive)):
                row = _record("amc", f"a={a},g={g_model},var={vname}", B, rep, th, v, n, 0, 0.0, var_theory)
                rows.append(row)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def cmd_e1d(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    from .simulate import run_srs

    srs = run_srs(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed)
    parts = [srs]
    for a in args.a:
        parts.append(run_amc(pop, args.target, args.g_model, a, budgets=args.budgets,
                             R=args.repeats, seed=args.seed))
    records = pd.concat(parts, ignore_index=True)
    metrics = summarize(records, pop, args.target, srs_records=srs)
    metrics.to_csv(METRICS_DIR / "e1d_metrics.csv", index=False)
    records.to_parquet(METRICS_DIR / "e1d_records.parquet", index=False)
    pd.set_option("display.width", 240)
    print("\n" + metrics[metrics["method"] == "amc"].to_string(index=False))
    plot_f1_2(metrics, pop, args.target, args.g_model, FIGURES_DIR / "f1_2.png")
    print(f"\n已写出 {METRICS_DIR / 'e1d_metrics.csv'}、F1.2")


def plot_f1_2(metrics: pd.DataFrame, pop: Population, target: str, g_model: str, out) -> None:
    """F1.2：AMC 的 VRR 随 a 的变化（模拟点、解析曲线），两种方差估计的覆盖率。"""
    setup_matplotlib()
    budget = 800
    d = metrics[metrics["method"] == "amc"]
    g = d[d["budget"] == budget].copy()
    g["a"] = g["config"].str.extract(r"a=([0-9.]+)")[0].astype(float)
    y, N = pop.y(target), pop.N
    n = int(budget // C_H)
    srs_var = float(pop.s2(target) * (1 / n - 1 / N))  # 解析的 SRS 方差（含 fpc）
    a_grid = np.linspace(0.02, 0.95, 200)
    sigma2 = np.array([theoretical_variance(y, pop.strata("g", g_model=g_model, K=2), a) / n
                       for a in a_grid])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    for vname, color, style in (("batch", "C0", "-"), ("naive", "C3", "--")):
        sub = g[g["config"].str.contains(f"var={vname}")].sort_values("a")
        ax1.plot(sub["a"], sub["vrr"], style, marker="o", color=color, ms=6,
                 label={"batch": "batch means", "naive": r"朴素 $s^2/n$"}[vname])
    ax1.plot(a_grid, srs_var / sigma2, ":", color="C7", lw=1.5, label="解析")
    ax1.axhline(1.0, color="black", lw=1, label="SRS")
    ax1.set_xlabel(r"链参数 $a$（$a\to0$ 等于分层，$a=1/2$ 等于 SRS，$a\to1$ 发散）")
    ax1.set_ylabel(f"VRR（B={budget}）")
    ax1.set_title("F1.2  AMC 的 VRR 随 a 的变化", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.plot(g[g["config"].str.contains("var=batch")].sort_values("a")["a"],
             g[g["config"].str.contains("var=batch")].sort_values("a")["coverage"],
             "o-", color="C0", label="batch means")
    ax2.plot(g[g["config"].str.contains("var=naive")].sort_values("a")["a"],
             g[g["config"].str.contains("var=naive")].sort_values("a")["coverage"],
             "s--", color="C3", label="朴素 s²/n")
    ax2.axhline(0.95, color="black", lw=1, ls=":")
    ax2.set_xlabel(r"链参数 $a$")
    ax2.set_ylabel("95% 区间覆盖率")
    ax2.set_title("两种方差估计的覆盖率", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    e1d = sub.add_parser("e1d", help="对偶马尔可夫链（F1.2）")
    e1d.add_argument("--target", default="qwen2.5-14b")
    e1d.add_argument("--table", default=None)
    e1d.add_argument("--g-model", dest="g_model", default="qwen2.5-7b")
    e1d.add_argument("--a", type=lambda t: tuple(float(x) for x in t.split(",")), default=A_GRID)
    e1d.add_argument("--budgets", type=lambda t: tuple(int(x) for x in t.split(",")), default=BUDGETS)
    e1d.add_argument("--repeats", type=int, default=10_000)
    e1d.add_argument("--seed", type=int, default=DEFAULT_SEED)
    e1d.set_defaults(func=cmd_e1d)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
