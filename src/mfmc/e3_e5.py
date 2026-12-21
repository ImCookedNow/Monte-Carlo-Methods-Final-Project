"""E3（控制变量选择）与 E5（残差重要性抽样）。规划 6.6。

E3：把 MFMC 的控制变量从二值的 Y_L 换成各种协变量 Z，比较 VRR。
    python -m src.mfmc.e3_e5 e3 --target qwen2.5-14b
    产出 T3.1、F3.1、F3.2。

E5：残差重要性抽样，扫 ε。需要全量 g（摊销口径）。
    python -m src.mfmc.e3_e5 e5 --target qwen2.5-14b
    产出 F5.1、T5.1、F5.2。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .collect import load_models
from .config import DEFAULT_SEED, FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib
from .e0 import r_star
from .population import Population, load_population
from .simulate import BUDGETS, C_H, RECORD_COLUMNS, _record, summarize

Z = 1.96


# ---------------------------------------------------------------- 协变量的构造
# 规划 2.6 的四种构造 (a)–(d)。p_L(i) 就是真值表里辅助模型那一行的 p_correct。


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibration(pilot_p: np.ndarray, pilot_y: np.ndarray) -> tuple[float, float]:
    """规划 2.6(d)：用 pilot 的配对数据拟合 g = σ(a + b·logit p_L)。

    逻辑回归（两点法初始化 + 牛顿迭代），返回 (a, b)。pilot 全对或全错时
    退化为常数（b=0, a=logit(均值)）。
    """
    x = logit(pilot_p)
    ybar = pilot_y.mean()
    if ybar <= 0 or ybar >= 1:
        return float(np.log(ybar / (1 - ybar)) if 0 < ybar < 1 else 0.0), 0.0
    a, b = np.log(ybar / (1 - ybar)), 1.0
    for _ in range(50):
        eta = np.clip(a + b * x, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        w = mu * (1 - mu) + 1e-9
        g = np.array([np.sum(mu - pilot_y), np.sum((mu - pilot_y) * x)])
        H = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


def oracle_calibration(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """用全量真值拟合校准（E3 的 oracle 口径：β 与分配都用真值）。"""
    return fit_calibration(p, y)


def apply_calibration(p: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(a + b * logit(p), -30, 30)))


def build_covariates(pop: Population, target: str) -> dict[str, dict]:
    """列出 E3 要比较的全部协变量。每个是 {z, aux, kind}（z 是 (N,) 或 (N,k)）。

    kind="binary"：Y_L；"cont"：连续；"vector"：多元（用最小二乘的 R²）。
    集成 p̄ 用全部辅助模型的简单平均（规划 2.6(c)）；E0 发现它被弱模型稀释，
    所以另列一个只用较强模型的版本作对照。校准 g（规划 2.6d）在这里用全量
    真值拟合，是 oracle 口径；pilot 版本在 E4 里。
    """
    y = pop.y(target)
    aux_all = [m for m in pop.models if m != target]
    out = {}
    for m in aux_all:
        out[f"Y_L:{m}"] = {"z": pop.y(m), "aux": m, "kind": "binary"}
        out[f"p_L:{m}"] = {"z": pop.p(m), "aux": m, "kind": "cont"}
    # 集成：全部辅助模型的简单平均，成本按池里最贵的算
    out["pbar:all"] = {"z": np.mean([pop.p(m) for m in aux_all], axis=0),
                       "aux": max(aux_all, key=lambda m: load_models()[m]["n_params"]),
                       "kind": "cont"}
    # 只用较强的那一半（按参数量排序取上半），对照"弱模型稀释"
    ranked = sorted(aux_all, key=lambda m: load_models()[m]["n_params"])
    strong = ranked[len(ranked) // 2:]
    out["pbar:strong"] = {"z": np.mean([pop.p(m) for m in strong], axis=0),
                          "aux": max(strong, key=lambda m: load_models()[m]["n_params"]),
                          "kind": "cont"}
    # 校准 g 与向量协变量：每个辅助模型各做一份
    for m in aux_all:
        a, b = oracle_calibration(pop.p(m), y)
        out[f"cal:{m}"] = {"z": apply_calibration(pop.p(m), a, b), "aux": m, "kind": "cont",
                           "cal": (a, b)}
        out[f"vec:{m}"] = {"z": np.column_stack([pop.y(m), pop.p(m)]), "aux": m, "kind": "vector"}
    return out


def rho_z(z, y: np.ndarray) -> float:
    """Corr(Y_H, Z)；向量时取多元回归的 R 开方（规划 E3 第 1 步）。"""
    if z.ndim == 1:
        return float(np.corrcoef(y, z)[0, 1])
    A = np.column_stack([np.ones(len(y)), z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return float(np.sqrt(r2))


# ---------------------------------------------------------------- E3 的估计量


def _ols_beta(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """β* = Σ^{-1} Cov(Z, Y_H)：一元时 Cov/Var，多元时 (Z'Z)^{-1} Z'Y 的斜率部分。"""
    if z.ndim == 1:
        return np.array([np.cov(y, z, ddof=1)[0, 1] / z.var(ddof=1)])
    A = np.column_stack([np.ones(len(y)), z])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return beta[1:]


def theta_hat_cv(y: np.ndarray, z: np.ndarray, s_n: np.ndarray, s_m: np.ndarray, beta) -> float:
    """θ̂ = ȳ_H(n) + β'·(Z̄(m) − Z̄(n))（规划 3.3，任意协变量）。"""
    zn, zm = z[s_n], z[s_m]
    if z.ndim == 1:
        zn, zm = zn[:, None], zm[:, None]
    return float(y[s_n].mean() + (zm.mean(axis=0) - zn.mean(axis=0)) @ beta)


def var_cv_oracle(y: np.ndarray, z: np.ndarray, beta, n: int, m: int, N: int) -> float:
    """θ̂ = ȳ_H(n) + β'·(Z̄(m) − Z̄(n)) 在嵌套无放回设计下的方差（oracle β）。

    关键的恒等式：令 e = Y_H − β'Z，则
        θ̂ = ȳ_H(n) + β'Z̄(m) − β'Z̄(n) = ē(n) + β'Z̄(m)。
    条件于 s_m，ē(n) 是 s_m 内一个 n 元子样本的均值，与 Z̄(m) 无关……但 ē(n)
    与 Z̄(m) 并不独立（两者都依赖 s_m）。用全方差公式：
        Var(θ̂) = Var(β'Z̄(m)) + E[Var(ē(n) | s_m)]
    其中 Var(β'Z̄(m)) = β'Σ_Zβ/m，Var(ē(n) | s_m) = S_e,m²(1/n − 1/m)，而
    S_e,m² 的期望是 S_e²。于是
        Var = β'Σ_Zβ/m + S_e²(1/n − 1/m)
    再用 β'Σ_Zβ = S_H² − S_e²（β 是总体回归系数，残差与 Z 正交），
        Var = S_H²/m + S_e²(1/n − 1/m)。
    无放回的有限总体修正再减去 S_H²/N：
        Var = S_H²/m + S_e²(1/n − 1/m) − S_H²/N。
    二值 Y_L 时 S_e² = S_H²(1−ρ²)，即 S_H²((1−ρ²)/n + ρ²/m − 1/N)（规划 3.3b）。
    """
    e = y - (z @ beta if z.ndim > 1 else beta[0] * z)
    S_e2 = e.var(ddof=1)
    S_H2 = y.var(ddof=1)
    return float(S_H2 / m + S_e2 * (1 / n - 1 / m) - S_H2 / N)


def allocate_cv(B: float, c_L: float, rho: float, N: int) -> tuple[int, int]:
    """MFMC 的 oracle 分配，对任意协变量：公式里的 ρ 换成 ρ_Z（规划 E3 第 2 步）。"""
    from .samplers import allocate_mfmc

    return allocate_mfmc(B, C_H, c_L, rho, N)


def _stable_hash(text: str) -> int:
    """稳定的字符串哈希（Python 内置 hash 每次进程都不同，不能用来定种子）。"""
    import hashlib

    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def run_cv(
    pop: Population,
    target: str,
    name: str,
    cov: dict,
    r: float,
    budgets=BUDGETS,
    R: int = 10_000,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """E3：一个协变量在一档 r 下的 MFMC 模拟（oracle 的 β 与分配）。

    协变量是辅助模型的输出，所以调用成本与 E2 相同：辅助模型在 m 题上评测。
    """
    y, z, N = pop.y(target), cov["z"], pop.N
    rho = rho_z(z, y)
    beta = _ols_beta(z, y)
    c_L = r * C_H
    rows = []
    for b_i, B in enumerate(budgets):
        n, m = allocate_cv(B, c_L, rho, N)
        if n == 0:
            print(f"E3：{name}、B={B}、r={r}、ρ_Z={rho:.3f} 下嵌套设计不可行，跳过")
            continue
        var_theory = var_cv_oracle(y, z, beta, n, m, N)
        rng = np.random.default_rng([seed, 30, b_i, _stable_hash(name), int(round(r * 1000))])
        for rep in range(R):
            s_m = rng.choice(N, size=m, replace=False)
            s_n = s_m[rng.choice(m, size=n, replace=False)]
            th = theta_hat_cv(y, z, s_n, s_m, beta)
            rows.append(_record("cv", f"{name},r={r}", B, rep, th, var_theory, n, m, c_L, var_theory))
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_difference(
    pop: Population, target: str, name: str, cov: dict, c_L: float, budgets=BUDGETS,
    R: int = 10_000, seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """差分估计量（M4，m=N）：辅助模型在全量题库上的结果已知。

    两种记账口径各跑一遍（config 里注明）：
    - amortized：全量结果已预计算、可复用，只对目标模型的调用计费，n = ⌊B/c_H⌋；
    - strict：先付 N·c_L 的全量费用，余下预算给目标模型，B < N·c_L 时不可行。
    cost 字段按各自的口径记。
    """
    y, z, N = pop.y(target), cov["z"], pop.N
    beta = _ols_beta(z, y)
    rows = []
    for b_i, B in enumerate(budgets):
        n_amort = int(B // C_H)
        n_strict = int((B - c_L * N) // C_H)
        plans = [("amortized", n_amort, C_H * n_amort)]
        if n_strict >= 2:
            plans.append(("strict", n_strict, C_H * n_strict + c_L * N))
        for mode, n, cost in plans:
            var_theory = var_cv_oracle(y, z, beta, n, N, N)
            config = f"{name},diff,{mode}"
            rng = np.random.default_rng([seed, 31, b_i, _stable_hash(config)])
            for rep in range(R):
                idx = rng.choice(N, size=n, replace=False)
                th = theta_hat_cv(y, z, idx, np.arange(N), beta)
                row = _record("difference", config, B, rep, th, var_theory, n, N, c_L, var_theory)
                row["cost"] = cost
                rows.append(row)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_e3(pop: Population, target: str, budgets=BUDGETS, R: int = 10_000,
           seed: int = DEFAULT_SEED, r_scan=(0.5, 0.25, 0.1, 0.05, 0.02, 0.01)) -> pd.DataFrame:
    """E3 全流程：各协变量在扫描 r 与真实成本比下的 VRR，加差分估计量。"""
    from .simulate import run_srs

    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    covs = build_covariates(pop, target)
    srs = run_srs(pop, target, budgets=budgets, R=R, seed=seed)
    parts = [srs]
    for name, cov in covs.items():
        r_list = list(r_scan) + [round(n_params[cov["aux"]] / n_params[target], 6)]
        for r in sorted(set(r_list)):
            df = run_cv(pop, target, name, cov, r, budgets=budgets, R=R, seed=seed)
            if len(df):
                parts.append(df)
        diff = run_difference(pop, target, name, cov, n_params[cov["aux"]] / n_params[target],
                              budgets=budgets, R=R, seed=seed)
        if len(diff):
            parts.append(diff)
    records = pd.concat(parts, ignore_index=True)
    metrics = summarize(records, pop, target, srs_records=srs)
    return metrics


def table_t3_1(pop: Population, target: str, metrics: pd.DataFrame) -> pd.DataFrame:
    """T3.1：每个 Z 的 ρ_Z、阈值成本比 r*、若干（r，预算）下的 VRR。"""
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    rows = []
    for name, cov in build_covariates(pop, target).items():
        rho = rho_z(cov["z"], pop.y(target))
        sub = metrics[(metrics["method"] == "cv") & metrics["config"].str.startswith(name + ",r=")]
        sub = sub.assign(r=sub["config"].str.extract(r"r=([0-9.]+)")[0].astype(float))
        row = {"covariate": name, "kind": cov["kind"], "aux": cov["aux"],
               "rho_Z": rho, "r_star": r_star(rho),
               "true_r": n_params[cov["aux"]] / n_params[target]}
        for B in (200, 800, 3200):
            for r in (0.01, 0.05, 0.1):
                g = sub[(sub["budget"] == B) & np.isclose(sub["r"], r)]
                row[f"vrr_B{B}_r{r}"] = float(g["vrr"].iloc[0]) if len(g) else np.nan
        diff = metrics[(metrics["method"] == "difference")
                       & metrics["config"].str.startswith(name + ",diff,amortized")]
        row["vrr_diff_B800_amortized"] = float(diff[diff["budget"] == 800]["vrr"].iloc[0]) if len(diff) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rho_Z", ascending=False).reset_index(drop=True)


def plot_f3_1(t31: pd.DataFrame, out) -> None:
    """F3.1：各控制变量的 ρ_Z 与 VRR 柱状图（同一设置 r=0.05、B=800）。"""
    setup_matplotlib()
    d = t31.sort_values("rho_Z")
    colors = d["kind"].map({"binary": "C0", "cont": "C1", "vector": "C2"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.42 * len(d) + 1.8), layout="constrained", sharey=True)
    ax1.barh(d["covariate"], d["rho_Z"], color=colors)
    ax1.set_xlabel(r"$\rho_Z$（向量取 $\sqrt{R^2}$）")
    ax1.set_title("与目标模型的相关性", fontsize=10)
    ax2.barh(d["covariate"], d["vrr_B800_r0.05"], color=colors)
    ax2.axvline(1.0, color="black", lw=1)
    ax2.set_xlabel("VRR（r=0.05，B=800）")
    ax2.set_title("同一成本比下的方差缩减比", fontsize=10)
    handles = [plt.Line2D([], [], color=c, lw=6, label=k) for k, c in
               (("二值 Y_L", "C0"), ("连续", "C1"), ("向量 (Y_L, p_L)", "C2"))]
    ax2.legend(handles=handles, fontsize=8, loc="lower right")
    fig.suptitle("F3.1  控制变量选择：相关性与 VRR")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_f3_2(t31: pd.DataFrame, out) -> None:
    """F3.2：各（控制变量，真实成本比）在（r，ρ）平面上的位置与阈值曲线。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    r_grid = np.geomspace(0.005, 1.0, 300)
    curve = np.sqrt(4 * r_grid / (1 + r_grid) ** 2)
    ax.plot(r_grid, curve, "k-", label=r"阈值 $\rho^2 = 4r/(1+r)^2$")
    ax.fill_between(r_grid, curve, 1.0, alpha=0.12, color="C2", label="MFMC 占优的区域")
    for _, g in t31.iterrows():
        color = {"binary": "C0", "cont": "C1", "vector": "C2"}[g["kind"]]
        ax.plot(g["true_r"], g["rho_Z"], "o", color=color, ms=7)
        ax.annotate(g["covariate"], (g["true_r"], g["rho_Z"]), textcoords="offset points",
                    xytext=(6, -2), fontsize=7)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r"成本比 $r$（真实值：参数量之比）")
    ax.set_ylabel(r"$\rho_Z$")
    ax.set_title("F3.2  各（控制变量，真实成本比）在可行域图上的位置")
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def cmd_e3(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    metrics = run_e3(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed)
    metrics.to_csv(METRICS_DIR / "e3_metrics.csv", index=False)
    t31 = table_t3_1(pop, args.target, metrics)
    t31.to_csv(METRICS_DIR / "e3_t3_1.csv", index=False)
    pd.set_option("display.width", 240)
    print("\nT3.1（按 ρ_Z 排序）\n" + t31.to_string(index=False))
    plot_f3_1(t31, FIGURES_DIR / "f3_1.png")
    plot_f3_2(t31, FIGURES_DIR / "f3_2.png")
    print(f"\n已写出 {METRICS_DIR / 'e3_metrics.csv'}、e3_t3_1.csv、F3.1、F3.2")


# ---------------------------------------------------------------- E5：残差重要性抽样


def make_proposal(g: np.ndarray, epsilon: float, N: int) -> np.ndarray:
    """q(i) = (1−ε)·√(g(1−g))/Σ√(g(1−g)) + ε/N（规划 3.4）。

    权重上界 1/(N·q(i)) ≤ 1/ε。ε=1 时是均匀分布。
    """
    g = np.clip(g, 1e-6, 1 - 1e-6)
    if epsilon >= 1.0:
        return np.full(N, 1.0 / N)
    w = np.sqrt(g * (1 - g))
    return (1 - epsilon) * w / w.sum() + epsilon / N


def run_is(
    pop: Population, target: str, g: np.ndarray, name: str, c_L: float, epsilon: float,
    budgets=BUDGETS, R: int = 10_000, seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """E5：残差重要性抽样（有放回）。两种记账口径各跑一遍。

    摊销：n = ⌊B/c_H⌋；严格：先扣全量 g 的费用 N·c_L，n = ⌊(B − N·c_L)/c_H⌋，
    预算不够时严格口径不可行。ε=1 时 q 均匀，估计量退化为差分估计量。
    每次重复额外记录有效样本量 ESS = n·w̄²/mean(w²)（规划 E5 的记录字段），
    写在 choice 列里。
    """
    y, N = pop.y(target), pop.N
    q = make_proposal(g, epsilon, N)
    # 解析方差：Var = (1/n)[Σ(Y−g)²/(N²q) − (θ − ḡ)²]
    var_one = np.sum((y - g) ** 2 / q) / N**2 - (y.mean() - g.mean()) ** 2
    rows = []
    for b_i, B in enumerate(budgets):
        plans = [("amortized", int(B // C_H), C_H * int(B // C_H))]
        n_strict = int((B - c_L * N) // C_H)
        if n_strict >= 2:
            plans.append(("strict", n_strict, C_H * n_strict + c_L * N))
        for mode, n, cost in plans:
            var_theory = var_one / n
            rng = np.random.default_rng(
                [seed, 50, b_i, _stable_hash(name), int(round(epsilon * 1000)), int(mode == "strict")]
            )
            for rep in range(R):
                idx = rng.choice(N, size=n, replace=True, p=q)
                w = 1.0 / (N * q[idx])  # Horvitz–Thompson 型权重
                term = (y[idx] - g[idx]) * w
                th = g.mean() + term.mean()
                v = term.var(ddof=1) / n
                ess = n * w.mean() ** 2 / (w**2).mean()
                row = _record("is", f"{name},eps={epsilon},{mode}", B, rep, th, v, n, 0, c_L, var_theory)
                row["cost"] = cost
                row["choice"] = f"ess={ess:.0f}"
                rows.append(row)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_e5(pop: Population, target: str, budgets=BUDGETS, R: int = 10_000,
           seed: int = DEFAULT_SEED, epsilons=(0.05, 0.1, 0.2, 0.5, 1.0)) -> pd.DataFrame:
    """E5 全流程：E0 中较好的几个 g，各扫一遍 ε。"""
    from .simulate import run_srs

    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    y = pop.y(target)
    srs = run_srs(pop, target, budgets=budgets, R=R, seed=seed)
    parts = [srs]
    cands = []
    for m in ("qwen2.5-3b", "qwen2.5-7b"):
        cands.append((f"p_L:{m}", pop.p(m), n_params[m] / n_params[target]))
        cands.append((f"cal:{m}", apply_calibration(pop.p(m), *oracle_calibration(pop.p(m), y)),
                      n_params[m] / n_params[target]))
    for name, g, r in cands:
        for eps in epsilons:
            df = run_is(pop, target, g, name, r * C_H, eps, budgets=budgets, R=R, seed=seed)
            if len(df):
                parts.append(df)
    records = pd.concat(parts, ignore_index=True)
    return summarize(records, pop, target, srs_records=srs)


def cmd_e5(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    metrics = run_e5(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed,
                     epsilons=tuple(args.epsilons))
    metrics.to_csv(METRICS_DIR / "e5_metrics.csv", index=False)
    pd.set_option("display.width", 240)
    print("\n" + metrics[metrics["method"] == "is"].to_string(index=False))
    plot_f5_1(metrics, FIGURES_DIR / "f5_1.png")
    plot_f5_2(metrics, pop, FIGURES_DIR / "f5_2.png")
    print(f"\n已写出 {METRICS_DIR / 'e5_metrics.csv'}、F5.1、F5.2")


def plot_f5_1(metrics: pd.DataFrame, out) -> None:
    """F5.1：IS 的 VRR 随 ε 的变化（每个 g 一条线，摊销口径，B=800）。"""
    setup_matplotlib()
    d = metrics[(metrics["method"] == "is") & (metrics["budget"] == 800)
                & metrics["config"].str.endswith("amortized")].copy()
    d["g"] = d["config"].str.split(",").str[0]
    d["eps"] = d["config"].str.extract(r"eps=([0-9.]+)")[0].astype(float)
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    for i, (g, sub) in enumerate(d.groupby("g")):
        sub = sub.sort_values("eps")
        ax.plot(sub["eps"], sub["vrr"], "o-", color=f"C{i}", label=g)
        ax.plot(sub["eps"], sub["vrr"] / sub["var_ratio"], "--", color=f"C{i}", lw=1, alpha=0.7)
    ax.axhline(1.0, color="black", lw=1, label="SRS")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\varepsilon$（1 即均匀 proposal）")
    ax.set_ylabel("VRR（摊销口径，B=800）")
    ax.set_title("F5.1  残差重要性抽样的方差缩减比随 ε 的变化\n实线：模拟；虚线：解析")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_f5_2(metrics: pd.DataFrame, pop: Population, out) -> None:
    """F5.2：同预算下 SRS、差分估计量（ε=1）与非均匀 IS（ε=0.1）的 RMSE 对照。"""
    setup_matplotlib()
    d = metrics[(metrics["method"] == "is") & metrics["config"].str.contains("p_L:qwen2.5-7b")
                & metrics["config"].str.endswith("amortized")]
    srs = metrics[metrics["method"] == "srs"]
    fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
    ax.plot(srs["budget"], srs["rmse"], "s-", color="black", label="SRS")
    for eps, color, label in ((1.0, "C0", "差分估计量（ε=1，均匀）"), (0.1, "C3", "残差 IS（ε=0.1）")):
        sub = d[d["config"].str.contains(f"eps={eps},")].sort_values("budget")
        ax.plot(sub["budget"], sub["rmse"], "o-", color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"预算 $B/c_H$")
    ax.set_ylabel("RMSE")
    ax.set_title("F5.2  同预算下的 RMSE 对照（g = 7B 的 p_correct，摊销口径）")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--target", default="qwen2.5-14b")
        p.add_argument("--table", default=None)
        p.add_argument("--budgets", type=lambda t: tuple(int(x) for x in t.split(",")), default=BUDGETS)
        p.add_argument("--repeats", type=int, default=10_000)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)

    e3 = sub.add_parser("e3", help="控制变量选择与辅助模型选择准则（T3.1、F3.1、F3.2）")
    common(e3)
    e3.set_defaults(func=cmd_e3)

    e5 = sub.add_parser("e5", help="残差重要性抽样（F5.1、T5.1、F5.2）")
    common(e5)
    e5.add_argument("--epsilons", type=lambda t: tuple(float(x) for x in t.split(",")),
                    default=(0.05, 0.1, 0.2, 0.5, 1.0))
    e5.set_defaults(func=cmd_e5)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()


