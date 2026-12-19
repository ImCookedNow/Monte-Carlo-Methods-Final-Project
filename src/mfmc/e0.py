"""E0：真值表的总体描述（规划 6.6 E0）。产出 T0.1–T0.3 与 F0.1。

这些量是后面所有实验的 oracle 值。命令：

    python -m src.mfmc.e0 --target qwen2.5-14b

写出：
    results/metrics/e0_models.csv            T0.1 模型表
    results/metrics/e0_correlations.csv      T0.2 相关矩阵（二值与连续）
    results/metrics/e0_variance_decomp.csv   E0 第 5 步的方差分解
    results/metrics/e0_feasibility.csv       T0.3 可行性预测表
    results/figures/f0_1.png                 F0.1 相关矩阵热图
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .collect import load_models
from .config import FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib
from .population import Population, load_population

R_SCAN = (0.5, 0.25, 0.1, 0.05, 0.02, 0.01)


def r2_of(y: np.ndarray, X: np.ndarray) -> float:
    """y 对 X 的多元回归 R²（带截距）。"""
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    return float(1.0 - resid @ resid / ((y - y.mean()) @ (y - y.mean())))


def rho_max(p_l: float, p_h: float) -> float:
    """二值控制变量的相关性上限（规划 3.3e）。"""
    s = np.sqrt(p_l * (1 - p_l) * p_h * (1 - p_h))
    return float((min(p_l, p_h) - p_l * p_h) / s)


def tau_of(rho: float, r: float) -> float:
    """τ = √(1−ρ²) + |ρ|√r（规划 3.3c）。"""
    return float(np.sqrt(1 - rho**2) + abs(rho) * np.sqrt(r))


def r_star(rho: float) -> float:
    """给定 ρ 时值得用辅助模型的成本比上限 r*（规划 3.3d）。"""
    if abs(rho) < 1e-12:
        return 0.0
    return float((1 - np.sqrt(1 - rho**2)) ** 2 / rho**2)


def table_models(pop: Population, target: str) -> pd.DataFrame:
    """T0.1：各模型的全量准确率、总体方差、相对目标模型的成本比。"""
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    return pd.DataFrame([
        {
            "model": m, "n_params_billion": n_params.get(m, np.nan),
            "acc": pop.theta(m), "S2": pop.s2(m),
            "r": n_params.get(m, np.nan) / n_params[target],
        }
        for m in pop.models
    ])


def table_correlations(pop: Population, target: str) -> pd.DataFrame:
    """T0.2：二值相关 ρ(Y_H,Y_L)、连续相关 ρ(Y_H,p_L)、回归 R²、相关性上限。"""
    y, p_h = pop.y(target), pop.theta(target)
    rows = []
    for m in pop.models:
        if m == target:
            continue
        y_l, p_l = pop.y(m), pop.p(m)
        rho = float(np.corrcoef(y, y_l)[0, 1])
        pbar = np.mean([pop.p(a) for a in pop.models if a != target], axis=0)
        rows.append({
            "aux": m, "acc": pop.theta(m),
            "rho_binary": rho,
            "rho_max": rho_max(pop.theta(m), p_h),
            "rho_over_max": rho / rho_max(pop.theta(m), p_h),
            "rho_pcorrect": float(np.corrcoef(y, p_l)[0, 1]),
            "rho_ensemble": float(np.corrcoef(y, pbar)[0, 1]),
            "R2_binary": rho**2,
            "R2_pcorrect": r2_of(y, p_l[:, None]),
            "R2_both": r2_of(y, np.column_stack([y_l, p_l])),
            "R2_all_pcorrect": r2_of(y, np.column_stack([pop.p(a) for a in pop.models if a != target])),
        })
    return pd.DataFrame(rows)


def variance_decomposition(y: np.ndarray, strata: list[np.ndarray]) -> tuple[float, float]:
    """组间方差 V_B 与组内方差 V_W（总体口径，二者之和是 S² 的 N/(N−1) 倍）。"""
    means = np.array([y[s].mean() for s in strata])
    sizes = np.array([len(s) for s in strata])
    v_b = float(np.sum(sizes * (means - y.mean()) ** 2) / len(y))
    return v_b, float(y.var() - v_b)


def table_variance_decomposition(pop: Population, target: str) -> pd.DataFrame:
    """E0 第 5 步：按学科、四大类、按 g 分位数分箱（K=2,4,8）的组间方差与分层上限。"""
    y = pop.y(target)
    rows = [ _decomp_row(y, pop.strata("subject"), "subject", len(pop.strata("subject")))]
    try:
        cat = pop.strata("category")
        rows.append(_decomp_row(y, cat, "category", len(cat)))
    except ValueError:  # 非 MMLU 的总体（如合成总体）没有四大类映射
        pass
    for m in pop.models:
        if m == target:
            continue
        for K in (2, 4, 8):
            rows.append(_decomp_row(y, pop.strata("g", g_model=m, K=K), f"g={m}", K))
    return pd.DataFrame(rows)


def _decomp_row(y: np.ndarray, strata: list[np.ndarray], by: str, K: int) -> dict:
    v_b, v_w = variance_decomposition(y, strata)
    return {"by": by, "K": K, "V_B": v_b, "V_W": v_w, "upper": (v_b + v_w) / v_w}


def table_feasibility(pop: Population, target: str, r_scan=R_SCAN) -> pd.DataFrame:
    """T0.3：每个（协变量，r）组合的 τ、阈值成本比 r*、理论 VRR 1/τ²、是否可行。"""
    corr = table_correlations(pop, target)
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    out = []
    for _, row in corr.iterrows():
        for cov, rho in (("Y_L", row["rho_binary"]), ("p_L", row["rho_pcorrect"])):
            for r in list(r_scan) + [n_params[row["aux"]] / n_params[target]]:
                tau = tau_of(rho, r)
                out.append({
                    "aux": row["aux"], "covariate": cov, "rho": rho, "r": r,
                    "tau": tau, "r_star": r_star(rho),
                    "vrr_theory": 1.0 / tau**2, "feasible": tau < 1.0,
                    "is_true_cost": r == n_params[row["aux"]] / n_params[target],
                })
    return pd.DataFrame(out)


def plot_f0_1(corr: pd.DataFrame, target: str, out) -> None:
    """F0.1：辅助模型的相关性热图（二值、连续、回归 R²）。"""
    setup_matplotlib()
    # 图例用 LaTeX 排版：组合字符 p̄（U+0304）在 YaHei 里没有字形，会显示成方框
    cols = ["rho_binary", "rho_pcorrect", "rho_ensemble", "R2_binary", "R2_pcorrect", "R2_both", "R2_all_pcorrect"]
    labels = [r"$\rho(Y_H,Y_L)$", r"$\rho(Y_H,p_L)$", r"$\rho(Y_H,\bar p)$",
              r"$R^2$: $Y_L$", r"$R^2$: $p_L$", r"$R^2$: $(Y_L,p_L)$", r"$R^2$: all $p_L$"]
    mat = corr.set_index("aux")[cols].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(corr)), corr["aux"])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center",
                    color="white" if mat[i, j] < 0.6 else "black", fontsize=9)
    ax.set_title(f"F0.1  各辅助模型与目标模型（{target}）的相关性")
    fig.colorbar(im, ax=ax, shrink=0.9)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def run_e0(pop: Population, target: str, out_dir=METRICS_DIR, fig_dir=FIGURES_DIR) -> dict[str, pd.DataFrame]:
    tables = {
        "models": table_models(pop, target),
        "correlations": table_correlations(pop, target),
        "variance_decomposition": table_variance_decomposition(pop, target),
        "feasibility": table_feasibility(pop, target),
    }
    for name, df in tables.items():
        df.to_csv(out_dir / f"e0_{name}.csv", index=False)
    plot_f0_1(tables["correlations"], target, fig_dir / "f0_1.png")
    return tables


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--target", default="qwen2.5-14b")
    parser.add_argument("--table", default=None, help="真值表路径，默认 data/truth_table.parquet")
    args = parser.parse_args(argv)

    ensure_dirs()
    pop = load_population(args.table) if args.table else load_population()
    tables = run_e0(pop, args.target)
    pd.set_option("display.width", 200)
    print(f"\nT0.1 模型表（目标 {args.target}）\n{tables['models'].to_string(index=False)}")
    print(f"\nT0.2 相关性\n{tables['correlations'].to_string(index=False)}")
    print(f"\n方差分解（分层收益上限）\n{tables['variance_decomposition'].to_string(index=False)}")
    print("\nT0.3 可行性预测（真实成本比）")
    print(tables["feasibility"][tables["feasibility"]["is_true_cost"]].to_string(index=False))
    print(f"\n图表：{FIGURES_DIR / 'f0_1.png'}")


if __name__ == "__main__":
    main()
