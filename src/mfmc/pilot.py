"""E4：两阶段（自适应）评估流程。规划第 5 节、6.6 E4。

pilot 阶段抽 n_pilot 道题，在上面同时评估目标模型和候选池里的全部辅助模型，
估计每个候选的 ρ̂、β̂、Ŝ²，选预测方差最小的组合并在剩余预算内定出 n、m；
主阶段在剩余题目里按 MFMC 设计抽样，用 β̂ 算估计量。pilot 与主阶段不重叠。

    python -m src.mfmc.pilot e4 --target qwen2.5-14b

产出 F4.1（RMSE 随 n_pilot）、F4.2（覆盖率）、F4.3（预测方差对实际）、T4.1（选中频率）。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .collect import load_models
from .config import DEFAULT_SEED, FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib
from .e0 import tau_of
from .e3_e5 import _stable_hash
from .population import Population, load_population
from .simulate import BUDGETS, C_H, RECORD_COLUMNS, _record, summarize

PILOT_SIZES = (30, 50, 100, 200, 400)  # 规划 E4


class PilotFit:
    """pilot 上一个候选协变量的全部估计量。"""

    __slots__ = ("beta", "rho", "S_H2", "S_e2", "S_Z2", "var_beta", "tau")

    def __init__(self, z_pilot: np.ndarray, y_pilot: np.ndarray, r: float):
        n = len(y_pilot)
        zc, yc = z_pilot - z_pilot.mean(), y_pilot - y_pilot.mean()
        szz, syy = float(zc @ zc), float(yc @ yc)
        self.S_Z2 = szz / (n - 1)
        self.S_H2 = syy / (n - 1)
        if szz <= 1e-12 or syy <= 1e-12:
            # pilot 上协变量是常数（比如全对）或 y 全同：β̂ 不可估。
            # β=0 的候选等价于 SRS 还要白付辅助模型的钱，标成不可选。
            self.beta, self.rho, self.S_e2, self.var_beta = 0.0, 0.0, self.S_H2, np.inf
            self.tau = np.inf
        else:
            self.beta = float(zc @ yc / szz)
            e = yc - self.beta * zc
            self.S_e2 = float(e @ e / (n - 2)) if n > 2 else float(e @ e / n)  # 残差均方
            self.rho = float(zc @ yc / np.sqrt(szz * syy))
            self.var_beta = self.S_e2 / szz  # Var(β̂) = σ_e² / Σ(Z_i − Z̄)²
            self.tau = tau_of(self.rho, r)


def predicted_var(fit: PilotFit, n: int, m: int, N: int) -> float:
    """解析方差的 plug-in（规划 3.3b 的任意协变量形式，见 e3_e5.var_cv_oracle）。"""
    return fit.S_H2 / m + fit.S_e2 * (1 / n - 1 / m) - fit.S_H2 / N


def variance_hat(fit: PilotFit, n: int, m: int, N: int) -> float:
    """每次重复的方差估计：plug-in + β̂ 的不确定性项（规划 6.5）。

        v̂ = 解析方差的 plug-in + Ŝ_Z²·(1/n − 1/m)·V̂ar(β̂)

    漏掉第二项覆盖率会偏低。
    """
    return predicted_var(fit, n, m, N) + fit.S_Z2 * (1 / n - 1 / m) * fit.var_beta


def run_two_stage(
    pop: Population,
    target: str,
    candidates: list[tuple[str, np.ndarray, float]],
    n_pilot: int,
    budgets=BUDGETS,
    R: int = 10_000,
    seed: int = DEFAULT_SEED,
    charge_pilot: bool = True,
) -> pd.DataFrame:
    """E4：给定 pilot 规模，对每档预算重复 R 次。

    candidates：[(名字, 全量协变量, 成本比 r)]。pilot 上要评估候选池里的全部
    辅助模型，费用 n_pilot·(c_H + Σ c_L)；charge_pilot=False 时不计（F4.1 的
    第三条参考线，用来分离"估计误差"和"pilot 占用预算"两种效应）。
    所有候选的 τ̂ ≥ 1 或嵌套不可行时退回 SRS（fallback=1）。
    """
    y, N = pop.y(target), pop.N
    c_L_total = sum(r for _, _, r in candidates)
    rows = []
    key = _stable_hash(candidates[0][0])
    for b_i, B in enumerate(budgets):
        rng = np.random.default_rng([seed, 40, b_i, n_pilot, key, int(charge_pilot)])
        pilot_cost = n_pilot * (C_H + c_L_total) if charge_pilot else 0.0
        remaining = B - pilot_cost
        if remaining < 2:
            print(f"E4：B={B}、n_pilot={n_pilot} 扣除 pilot 费用后预算不够，跳过")
            continue
        for rep in range(R):
            pilot_idx = rng.choice(N, size=n_pilot, replace=False)
            in_pool = np.ones(N, dtype=bool)
            in_pool[pilot_idx] = False
            pool = np.flatnonzero(in_pool)
            y_pilot = y[pilot_idx]

            # ---- 选择：预测方差最小的候选
            best = None  # (预测方差, 名字, fit, n, m)
            for name, z, r in candidates:
                fit = PilotFit(z[pilot_idx], y_pilot, r)
                if fit.tau >= 1.0 or not np.isfinite(fit.tau) or np.isinf(fit.var_beta):
                    continue  # 不达标，或 pilot 上不可估（常数协变量 / y 全同）
                from .samplers import allocate_mfmc

                n, m = allocate_mfmc(remaining, C_H, r * C_H, fit.rho, len(pool))
                if n == 0:
                    continue
                pred = predicted_var(fit, n, m, N)
                if best is None or pred < best[0]:
                    best = (pred, name, fit, n, m)

            if best is None:  # 全部候选不达标：退回 SRS
                n = int(remaining // C_H)
                idx = pool[rng.choice(len(pool), size=n, replace=False)]
                th = float(y[idx].mean())
                v = float(y[idx].var(ddof=1) * (1 / n - 1 / N))
                # 退回后的方法就是 SRS，没有自己的"理论方差"，记 NaN
                row = _record("two_stage", f"npilot={n_pilot}", B, rep, th, v, n, 0, 0.0, np.nan)
                row["fallback"], row["choice"] = 1, "srs"
                row["cost"] = remaining
                rows.append(row)
                continue

            pred, name, fit, n, m = best
            z = dict((nm, zz) for nm, zz, _ in candidates)[name]
            r = dict((nm, rr) for nm, _, rr in candidates)[name]
            # ---- 主阶段：在剩余题目里做嵌套抽样
            s_m = pool[rng.choice(len(pool), size=m, replace=False)]
            s_n = s_m[rng.choice(m, size=n, replace=False)]
            th = float(y[s_n].mean() + fit.beta * (z[s_m].mean() - z[s_n].mean()))
            v = variance_hat(fit, n, m, N)
            row = _record("two_stage", f"npilot={n_pilot}", B, rep, th, v, n, m, r * C_H, pred)
            row["fallback"], row["choice"] = 0, name
            row["cost"] = pilot_cost + C_H * n + r * C_H * m
            rows.append(row)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def build_pool(pop: Population, target: str, pool: str) -> list[tuple[str, np.ndarray, float]]:
    """规划 E4 的三种候选池：一个预定的辅助模型 / 全部二值协变量 / 全部连续协变量。"""
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    aux_all = [m for m in pop.models if m != target]
    if pool == "one":
        # 预定：真实成本比下最接近可行的那一个（ρ 最高的）
        pick = max(aux_all, key=lambda m: pop.rho(target, m))
        return [(f"Y_L:{pick}", pop.y(pick), n_params[pick] / n_params[target])]
    if pool == "binary":
        return [(f"Y_L:{m}", pop.y(m), n_params[m] / n_params[target]) for m in aux_all]
    if pool == "cont":
        return [(f"p_L:{m}", pop.p(m), n_params[m] / n_params[target]) for m in aux_all]
    raise ValueError(f"未知的候选池 {pool!r}")


def run_e4(
    pop: Population, target: str, budgets=BUDGETS, R: int = 10_000, seed: int = DEFAULT_SEED,
    pools=("one", "binary", "cont"), n_pilots=PILOT_SIZES, r_override: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E4 全流程。真实成本比下没有任何候选达标（E0 的结论），两阶段方法只会
    一直退回 SRS，学不到东西；所以默认另跑一组把成本比压到可行区的扫描
    （规划 E4：r 取真实值加 0.05、0.01），这里对每个候选统一用 r_override。
    """
    from .simulate import run_srs

    srs = run_srs(pop, target, budgets=budgets, R=R, seed=seed)
    parts = [srs]
    for pool in pools:
        cand = build_pool(pop, target, pool)
        if r_override is not None:
            cand = [(nm, z, r_override) for nm, z, _ in cand]
        tag_r = f"r={r_override}" if r_override is not None else "r=true"
        for n_pilot in n_pilots:
            for charged in (True, False):
                df = run_two_stage(pop, target, cand, n_pilot, budgets=budgets, R=R, seed=seed,
                                   charge_pilot=charged)
                if len(df):
                    df["config"] = df["config"] + f",{pool},{tag_r},{'charged' if charged else 'free'}"
                    parts.append(df)
    records = pd.concat(parts, ignore_index=True)
    metrics = summarize(records, pop, target, srs_records=srs)
    return records, metrics


def table_t4_1(records: pd.DataFrame) -> pd.DataFrame:
    """T4.1：各候选被选中的频率（按 n_pilot、候选池），以及退回 SRS 的频率。"""
    d = records[records["method"] == "two_stage"].copy()
    d["n_pilot"] = d["config"].str.extract(r"npilot=(\d+)")[0].astype(int)
    d["pool"] = d["config"].str.split(",").str[1]
    out = d.groupby(["pool", "n_pilot", "choice"], dropna=False).size().rename("count").reset_index()
    out["freq"] = out["count"] / out.groupby(["pool", "n_pilot"])["count"].transform("sum")
    return out.pivot_table(index=["pool", "n_pilot"], columns="choice", values="freq").fillna(0.0)


def plot_f4(metrics: pd.DataFrame, records: pd.DataFrame, fig_dir) -> None:
    setup_matplotlib()
    d = metrics[metrics["method"] == "two_stage"].copy()
    d["n_pilot"] = d["config"].str.extract(r"npilot=(\d+)")[0].astype(int)
    d["pool"] = d["config"].str.split(",").str[1]
    d["charged"] = d["config"].str.endswith("charged")
    colors = {"one": "C0", "binary": "C1", "cont": "C2"}
    budget = 800
    srs = metrics[(metrics["method"] == "srs") & (metrics["budget"] == budget)]["rmse"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, col in ((ax1, "rmse"), (ax2, "coverage")):
        for (pool, charged), g in d[d["budget"] == budget].groupby(["pool", "charged"]):
            g = g.sort_values("n_pilot")
            ax.plot(g["n_pilot"], g[col], "-" if charged else "--", marker="o", color=colors[pool],
                    label=f"{pool}（{'计入' if charged else '不计'} pilot 费用）")
        if col == "rmse":
            ax.axhline(srs, color="black", lw=1.2, label="SRS")
        else:
            ax.axhline(0.95, color="black", lw=1.2, ls=":", label="名义 95%")
        ax.set_xscale("log")
        ax.set_xlabel(r"pilot 规模 $n_{\mathrm{pilot}}$")
        ax.set_title({"rmse": "F4.1  RMSE", "coverage": "F4.2  覆盖率"}[col] + f"（B={budget}）", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.savefig(fig_dir / "f4_1.png", dpi=200)
    plt.close(fig)

    # F4.3：预测方差对实际方差。每个设置一个点：x 是 R 次重复里 pilot 给出的
    # 预测方差的平均值（records 的 var_theory；退回 SRS 的行没有预测方差，
    # 自动被 mean 跳过），y 是这 R 次估计的实际方差。按（池，r）分面。
    rec = records[records["method"] == "two_stage"].copy()
    rec["n_pilot"] = rec["config"].str.extract(r"npilot=(\d+)")[0].astype(int)
    rec["pool"] = rec["config"].str.split(",").str[1]
    rec["r"] = rec["config"].str.split(",").str[2]
    agg = rec.groupby(["pool", "r", "n_pilot", "budget"]).agg(
        pred=("var_theory", "mean"), actual=("theta_hat", "var")
    ).dropna(subset=["pred"]).reset_index()
    fig, ax = plt.subplots(figsize=(5.5, 4.6), layout="constrained")
    for (pool, r), g in agg.groupby(["pool", "r"]):
        ax.scatter(g["pred"], g["actual"], s=16, color=colors[pool],
                   label=f"{pool}，{r}" if r == "r=0.05" else None,
                   alpha=0.25 if r != "r=0.05" else 1.0)
    lim = [agg["pred"].min() * 0.8, agg[["pred", "actual"]].max().max() * 1.2]
    ax.plot(lim, lim, "k--", lw=1, label="y = x")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("预测方差（pilot 的 plug-in，R 次平均）")
    ax.set_ylabel("实际方差")
    ax.set_title("F4.3  预测方差对实际方差（深色：r=0.05）", fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(fig_dir / "f4_3.png", dpi=200)
    plt.close(fig)


def cmd_e4(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    rec_true, met_true = run_e4(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed,
                                pools=args.pools, n_pilots=tuple(args.n_pilots))
    rec_005, met_005 = run_e4(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed,
                              pools=args.pools, n_pilots=tuple(args.n_pilots), r_override=0.05)
    rec_001, met_001 = run_e4(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed,
                              pools=args.pools, n_pilots=tuple(args.n_pilots), r_override=0.01)
    records = pd.concat([rec_true, rec_005, rec_001], ignore_index=True)
    metrics = pd.concat([met_true, met_005, met_001], ignore_index=True).drop_duplicates(
        subset=["method", "config", "budget"], keep="first")
    metrics.to_csv(METRICS_DIR / "e4_metrics.csv", index=False)
    records.to_parquet(METRICS_DIR / "e4_records.parquet", index=False)
    t41 = table_t4_1(records)
    t41.to_csv(METRICS_DIR / "e4_t4_1.csv")
    plot_f4(metrics, records, FIGURES_DIR)
    pd.set_option("display.width", 240)
    print("\nE4 指标\n" + metrics[metrics["method"] == "two_stage"].to_string(index=False))
    print("\nT4.1 选中频率\n" + t41.to_string())
    print(f"\n已写出 {METRICS_DIR / 'e4_metrics.csv'}、e4_t4_1.csv、F4.1、F4.3")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    e4 = sub.add_parser("e4", help="两阶段自适应分配")
    e4.add_argument("--target", default="qwen2.5-14b")
    e4.add_argument("--table", default=None)
    e4.add_argument("--budgets", type=lambda t: tuple(int(x) for x in t.split(",")), default=BUDGETS)
    e4.add_argument("--repeats", type=int, default=10_000)
    e4.add_argument("--seed", type=int, default=DEFAULT_SEED)
    e4.add_argument("--pools", nargs="+", default=["one", "binary", "cont"], choices=["one", "binary", "cont"])
    e4.add_argument("--n-pilots", dest="n_pilots", type=lambda t: tuple(int(x) for x in t.split(",")),
                    default=PILOT_SIZES)
    e4.set_defaults(func=cmd_e4)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
