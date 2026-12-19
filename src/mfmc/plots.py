"""计划内图表（规划 6.7）。records 由各实验 CLI 先生成，这里只负责画。

    python -m src.mfmc.plots f1_1            # E1a 的 F1.1
    python -m src.mfmc.plots f2              # E2 的 F2.1、F2.2、T2.1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .collect import load_models
from .config import FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib
from .population import load_population


def plot_f1_1(records: pd.DataFrame, out: Path) -> Path:
    """F1.1：SRS 的经验方差对解析方差（规划 E1a）。

    每档预算画两个点：R 次估计的经验方差、解析方差 S_H²(1/n−1/N)，
    并标注两者的比值（规划 6.5 的理论—模拟一致性指标）。
    """
    setup_matplotlib()
    var_emp = records.groupby("budget")["theta_hat"].var(ddof=1).sort_index()
    var_theory = records.groupby("budget")["var_theory"].first().sort_index()
    R = int(records.groupby("budget").size().iloc[0])

    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    ax.plot(var_emp.index, var_emp.values, "o-", label="经验方差")
    ax.plot(var_theory.index, var_theory.values, "--", label=r"解析方差 $S_H^2(1/n-1/N)$")
    for budget, v in var_emp.items():
        ratio = v / var_theory[budget]
        ax.annotate(f"{ratio:.2f}", (budget, v), textcoords="offset points",
                    xytext=(0, 8), fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"预算 $B/c_H$（$c_H=1$，即 $n$）")
    ax.set_ylabel(r"$\operatorname{Var}(\hat\theta)$")
    ax.set_title(f"F1.1  SRS 的经验方差对解析方差（R={R}）")
    ax.grid(alpha=0.3)
    ax.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def cmd_f1_1(args: argparse.Namespace) -> None:
    records = pd.read_parquet(args.records)
    out = Path(args.out) if args.out else FIGURES_DIR / "f1_1.png"
    ensure_dirs()
    print(f"已写出 {plot_f1_1(records, out)}")


def _split_e2(metrics: pd.DataFrame) -> pd.DataFrame:
    """把 e2_metrics.csv 的 config 拆成 aux / r 两列。"""
    df = metrics[metrics["method"] == "mfmc"].copy()
    df["aux"] = df["config"].str.extract(r"aux=([^,]+)")
    df["r"] = df["config"].str.extract(r"r=([0-9.]+)").astype(float)
    return df


def plot_f2_1(metrics: pd.DataFrame, rho: dict[str, float], budget: int, N: int, out: Path) -> Path:
    """F2.1：MFMC 的 VRR 随 r 的变化，每条线一个辅助模型（规划 E2）。

    点是模拟值；虚线是解析曲线 (c_H/B − 1/N)/(c_H τ²/B − 1/N)，只在可行的一段
    画；竖直虚线是各模型的阈值成本比 r*。模拟里嵌套不可行的 r 档没有点，
    这是 E2 的正式结果（规划 6.5：不可行的设置不参与比较）。
    """
    setup_matplotlib()
    df = _split_e2(metrics)
    df = df[df["budget"] == budget]
    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    r_grid = np.geomspace(0.008, 0.6, 300)
    for i, (aux, g) in enumerate(df.groupby("aux")):
        color = f"C{i}"
        ax.plot(g["r"], g["vrr"], "o", color=color, ms=6, label=f"{aux}（ρ={rho[aux]:.2f}）")
        r_star = (1 - np.sqrt(1 - rho[aux] ** 2)) ** 2 / rho[aux] ** 2
        r_nest = rho[aux] ** 2 / (1 - rho[aux] ** 2)  # 嵌套可行的下界：ρ² > r/(1+r)
        tau = np.sqrt(1 - rho[aux] ** 2) + rho[aux] * np.sqrt(r_grid)
        ok = (tau < 1) & (r_grid < r_nest) & (tau**2 > 1 / N / budget)  # 分母为正
        curve = (1 / budget - 1 / N) / (tau[ok] ** 2 / budget - 1 / N)
        ax.plot(r_grid[ok], curve, "--", color=color, lw=1.2)
        ax.axvline(r_star, color=color, ls=":", lw=0.9, alpha=0.8)
    ax.axhline(1.0, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel(r"成本比 $r=c_L/c_H$")
    ax.set_ylabel("VRR（同预算下 Var$_{SRS}$/Var$_{MFMC}$）")
    ax.set_title(f"F2.1  MFMC 的方差缩减比随成本比的变化（B={budget}，R={int(df['repeats'].iloc[0])}）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, loc="lower left")  # 右上角会盖住 7B 曲线在 r* 附近的那段
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_f2_2(metrics: pd.DataFrame, srs: pd.DataFrame, aux: str, out: Path,
              cheap_r: float = 0.01) -> Path:
    """F2.2：RMSE 随预算的变化，SRS 与同一个辅助模型的 MFMC（规划 E2）。

    两栏对照：左栏是辅助模型的真实成本比，右栏是足够便宜的 r=cheap_r。
    同一个辅助模型，只因成本比不同，一边不比 SRS 好、一边明显更好——
    把"值不值得用只取决于 τ"这件事放在一张图里。
    """
    setup_matplotlib()
    true_r = load_models()[aux]["n_params"] / load_models()["qwen2.5-14b"]["n_params"]
    df = _split_e2(metrics)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    for ax, r, tag in zip(axes, (true_r, cheap_r), ("真实成本比", "足够便宜")):
        ax.plot(srs["budget"], srs["rmse"], "s-", color="black", label="SRS")
        g = df[(df["aux"] == aux) & np.isclose(df["r"], r)].sort_values("budget")
        if len(g):
            ax.plot(g["budget"], g["rmse"], "o-", color="C3",
                    label=f"MFMC（VRR {g['vrr'].min():.2f}–{g['vrr'].max():.2f}）")
        else:
            ax.text(0.5, 0.5, "嵌套设计不可行", transform=ax.transAxes, ha="center", color="C3")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"预算 $B/c_H$")
        ax.set_title(f"{tag}：r={r:.3g}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("RMSE")
    fig.suptitle(f"F2.2  RMSE 随预算的变化（{aux}）")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def cmd_f2(args: argparse.Namespace) -> None:
    metrics = pd.read_csv(METRICS_DIR / "e2_metrics.csv")
    pop = load_population(args.table) if args.table else load_population()
    rho = {m: pop.rho(args.target, m) for m in pop.models if m != args.target}
    ensure_dirs()
    print(f"已写出 {plot_f2_1(metrics, rho, args.budget, pop.N, FIGURES_DIR / 'f2_1.png')}")
    # T2.1：真实成本比下，每个辅助模型在各预算的 VRR
    df = _split_e2(metrics)
    true_r = {aux: load_models()[aux]["n_params"] / load_models()[args.target]["n_params"]
              for aux in rho}
    rows = [df[(df["aux"] == aux) & np.isclose(df["r"], r, atol=1e-4)] for aux, r in true_r.items()]
    t21 = pd.concat(rows).assign(true_r=lambda d: d["aux"].map(true_r))
    t21.to_csv(METRICS_DIR / "e2_t2_1_true_cost.csv", index=False)
    print(f"已写出 {METRICS_DIR / 'e2_t2_1_true_cost.csv'}（T2.1）")
    # F2.2：取相关性最高的辅助模型，对照"真实成本比"与"足够便宜"两栏
    srs = metrics[metrics["method"] == "srs"]
    best_aux = max(rho, key=rho.get)
    print(f"已写出 {plot_f2_2(metrics, srs, args.f2_2_aux or best_aux, FIGURES_DIR / 'f2_2.png')}")


def plot_f2_3(phi_metrics: pd.DataFrame, beta_metrics: pd.DataFrame, aux: str, r: float,
              rho: float, beta_star: float, S_H2: float, S_L2: float, N: int, budget: int,
              out: Path) -> Path:
    """F2.3：方差随预算份额 φ 的变化（左）、随 β 的变化（右）。规划 E2c。

    左栏叠加解析曲线：固定 φ 下的方差 S_H²((1−ρ²)/n + ρ²/m − 1/N)；
    右栏叠加规划 3.3a 的抛物线 Var_min + S_L²(1/n − 1/m)(β − β*)²。
    """
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")

    d = phi_metrics[(phi_metrics["budget"] == budget) & (phi_metrics["method"] == "mfmc")].copy()
    d["phi"] = d["config"].str.extract(r"phi=([0-9.]+)")[0].astype(float)
    d = d.sort_values("phi")
    ax1.plot(d["phi"], d["var_emp"], "o", color="C0", label="模拟")
    phi_grid = np.linspace(0.0, 0.6, 200)
    var_grid = []
    for phi in phi_grid:
        n, m = int((1 - phi) * budget), int(phi * budget / r)
        m_eff = min(m, N)
        n_eff = n if m <= N else int(budget - r * m_eff)
        var_grid.append(S_H2 * ((1 - rho**2) / n_eff + rho**2 / m_eff - 1 / N) if m > 0 else np.nan)
    ax1.plot(phi_grid, var_grid, "--", color="C0", lw=1.2, label="解析")
    phi_star = rho * np.sqrt(r) / (np.sqrt(1 - rho**2) + rho * np.sqrt(r))
    ax1.axvline(phi_star, color="C0", ls=":", label=r"oracle 份额 $\phi^*$")
    ax1.set_xlabel(r"辅助模型的预算份额 $\phi = c_L m / B$")
    ax1.set_ylabel(r"$\operatorname{Var}(\hat\theta)$")
    ax1.set_title(r"随预算份额 $\phi$ 的变化", fontsize=10)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    b = beta_metrics[(beta_metrics["budget"] == budget) & (beta_metrics["method"] == "mfmc")].copy()
    b = b[~b["config"].str.contains("beta_abs")]
    b["factor"] = b["config"].str.extract(r"beta=([0-9.]+)")[0].astype(float)
    b = b.sort_values("factor")
    ax2.plot(b["factor"], b["var_emp"], "o", color="C3", label="模拟（β* 的倍数）")
    abs1 = beta_metrics[(beta_metrics["budget"] == budget) & beta_metrics["config"].str.contains("beta_abs")]
    ax2.plot(1.0 / beta_star, abs1["var_emp"], "s", color="C3", ms=7, label="β = 1（朴素差分）")
    f_grid = np.linspace(0.0, 2.1, 200)
    n0, m0 = int(b["n"].iloc[0]), int(b["m"].iloc[0])
    # 规划 3.3a 的抛物线，减去无放回修正 S_H²/N（3.3b）
    var_min = S_H2 * ((1 - rho**2) / n0 + rho**2 / m0 - 1 / N)
    ax2.plot(f_grid, var_min + S_L2 * (1 / n0 - 1 / m0) * ((f_grid - 1) * beta_star) ** 2,
             "--", color="C3", lw=1.2, label="解析抛物线")
    ax2.set_ylim(0.7 * var_min, float(b["var_emp"].max()) * 1.08)
    ax1.set_ylim(0.6 * d["var_emp"].min(), 1.25 * d["var_emp"].max())  # φ→0 处曲线发散，截掉
    ax2.set_xlabel(r"$\beta / \beta^*$")
    ax2.set_title(rf"随 $\beta$ 的变化（$\beta^*$={beta_star:.3f}）", fontsize=10)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle(f"F2.3  分配与系数的敏感性（{aux}，r={r:g}，B={budget}）")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_e1c(e1c_metrics: pd.DataFrame, e1b_metrics: pd.DataFrame, out: Path) -> Path:
    """E1 的汇总图：VRR 随预算的变化，按学科分层对照按 g 分箱分层（各 K）。"""
    setup_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained", sharey=True)
    subj = e1b_metrics[(e1b_metrics["config"] == "subject-prop") & (e1b_metrics["budget"] >= 200)]
    for ax, alloc, color in ((ax1, "prop", "C0"), (ax2, "neyman", "C3")):
        ax.axhline(1.0, color="black", lw=1, label="SRS")
        ax.plot(subj["budget"], subj["vrr"], "s--", color="gray", label="按学科分层")
        d = e1c_metrics[e1c_metrics["config"].str.contains(f"-{alloc}-")]
        for i, K in enumerate((2, 4, 8)):
            g = d[d["config"].str.contains(f"K{K}-")].sort_values("budget")
            ax.plot(g["budget"], g["vrr"], "o-", color=f"C{i + 1}", label=f"按 g 分 {K} 箱")
        ax.set_xscale("log")
        ax.set_xlabel(r"预算 $B/c_H$")
        ax.set_title({"prop": "比例分配", "neyman": "Neyman 分配"}[alloc], fontsize=10)
        ax.grid(alpha=0.3, which="both")
        # 左栏下方空、右栏上方空：图例各放在不遮曲线的位置
        ax.legend(fontsize=8, loc="lower right" if alloc == "prop" else "upper left",
                  bbox_to_anchor=(1.0, 0.0) if alloc == "prop" else (0.0, 1.0))
    ax1.set_ylabel("VRR")
    fig.suptitle("E1  分层抽样的方差缩减比（g = 7B 的 p_correct）")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def cmd_e2c(args: argparse.Namespace) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    rho, beta_star = pop.rho(args.target, args.aux), pop.beta_star(args.target, args.aux)
    out = plot_f2_3(pd.read_csv(METRICS_DIR / "e2c_phi_metrics.csv"),
                    pd.read_csv(METRICS_DIR / "e2c_beta_metrics.csv"),
                    args.aux, args.r, rho, beta_star, pop.s2(args.target), pop.s2(args.aux), pop.N,
                    args.budget, FIGURES_DIR / "f2_3.png")
    print(f"已写出 {out}")


def cmd_e1c(args: argparse.Namespace) -> None:
    ensure_dirs()
    out = plot_e1c(pd.read_csv(METRICS_DIR / "e1c_metrics.csv"),
                   pd.read_csv(METRICS_DIR / "e1b_metrics.csv"), FIGURES_DIR / "e1_strata.png")
    print(f"已写出 {out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    f11 = sub.add_parser("f1_1", help="SRS 的经验方差对解析方差（E1a，规划 F1.1）")
    f11.add_argument("--records", default=str(METRICS_DIR / "e1a_records.parquet"),
                     help="e1a 的 records parquet，由 simulate e1a 生成")
    f11.add_argument("--out", default=None, help="默认 results/figures/f1_1.png")
    f11.set_defaults(func=cmd_f1_1)

    f2 = sub.add_parser("f2", help="E2 的图表：F2.1、F2.2 和 T2.1")
    f2.add_argument("--target", default="qwen2.5-14b")
    f2.add_argument("--table", default=None)
    f2.add_argument("--budget", type=int, default=1600, help="F2.1 用哪档预算")
    f2.add_argument("--f2-2-aux", dest="f2_2_aux", default=None,
                    help="F2.2 画哪个辅助模型；默认取相关性最高的")
    f2.set_defaults(func=cmd_f2)

    f23 = sub.add_parser("f2_3", help="E2c 的 F2.3：预算份额与 β 的敏感性")
    f23.add_argument("--target", default="qwen2.5-14b")
    f23.add_argument("--table", default=None)
    f23.add_argument("--aux", default="qwen2.5-7b")
    f23.add_argument("--r", type=float, default=0.05)
    f23.add_argument("--budget", type=int, default=1600)
    f23.set_defaults(func=cmd_e2c)

    e1 = sub.add_parser("e1", help="E1 的汇总图：按学科对照按 g 分箱")
    e1.set_defaults(func=cmd_e1c)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
