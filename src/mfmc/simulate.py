"""重复重抽样与公共指标（规划 6.5 公共实验协议）。

每个 runner 对一个（方法，设置，预算）重复 R 次，每次记录一行；summarize
把记录汇总成偏差、方差、RMSE、VRR、覆盖率、区间宽度、理论—模拟一致性
和成本节省倍数。

用法（真值表在 data/truth_table.parquet 时）：

    python -m src.mfmc.simulate e1a --target qwen2.5-14b
    python -m src.mfmc.simulate e1b --target qwen2.5-14b
    python -m src.mfmc.simulate e2  --target qwen2.5-14b --aux qwen2.5-0.5b --r 0.5,0.25,0.1

真值表就绪前先用合成总体冒烟：

    python -m src.mfmc.simulate demo

或用示例真值表跑正式子命令（字段和正式表一致，只有 0.5B 一个模型）：

    python -m src.mfmc.simulate e1a --table data/raw/smoke_truth_table.parquet --target qwen2.5-0.5b --budgets 100
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import estimators, samplers
from .collect import load_models
from .config import DEFAULT_SEED, METRICS_DIR, ensure_dirs
from .population import Population, load_population, make_synthetic

BUDGETS = (100, 200, 400, 800, 1600, 3200)  # B/c_H，折合的目标模型调用次数（规划 6.5）
C_H = 1.0  # 成本按参数量归一化，c_H = 1（规划 6.3）
Z = 1.96  # 95% 置信区间（规划 6.5）

# 每次"重复"记录一行的公共字段（规划 6.5）。fallback/choice 给两阶段方法
# 留着（E4），其余方法是 NaN。
RECORD_COLUMNS = [
    "method", "config", "budget", "repeat",
    "theta_hat", "var_hat", "var_theory", "n", "m", "cost",
    "ci_low", "ci_high", "fallback", "choice",
]

METRIC_COLUMNS = [
    "method", "config", "budget", "repeats", "n", "m", "cost",
    "bias", "var_emp", "rmse", "coverage", "ci_width",
    "var_ratio", "vrr", "cost_saving",
]


def _rng(seed: int, *key: int) -> np.random.Generator:
    """给每个（实验，设置）一条只依赖 (seed, key) 的随机数流，与执行顺序无关。"""
    return np.random.default_rng([seed, *key])


def _record(method, config, budget, rep, theta, v, n, m, c_L, var_theory) -> dict:
    lo, hi = theta - Z * np.sqrt(v), theta + Z * np.sqrt(v)
    return {
        "method": method, "config": config, "budget": budget, "repeat": rep,
        "theta_hat": theta, "var_hat": v, "var_theory": var_theory,
        "n": n, "m": m, "cost": C_H * n + c_L * m,
        "ci_low": lo, "ci_high": hi,
        "fallback": None, "choice": None,
    }


def run_srs(
    pop: Population, target: str, budgets=BUDGETS, R: int = 10_000, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """E1a：无放回简单随机抽样。这组结果也是所有 VRR 的分母。"""
    y, N, S_H2 = pop.y(target), pop.N, pop.s2(target)
    rows = []
    for b_i, B in enumerate(budgets):
        n = int(B // C_H)
        if not 2 <= n <= N:
            print(f"E1a：B={B} 不可行（n={n}，N={N}），跳过")
            continue
        var_theory = S_H2 * (1.0 / n - 1.0 / N)
        rng = _rng(seed, 1, b_i)  # 1 = E1a
        for rep in range(R):
            idx = samplers.srs(rng, N, n)
            th = estimators.theta_hat_srs(y, idx)
            v = estimators.var_hat_srs(y, idx, N)
            rows.append(_record("srs", "none", B, rep, th, v, n, 0, 0.0, var_theory))
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_stratified(
    pop: Population,
    target: str,
    by: str,
    alloc: str = "prop",
    budgets=BUDGETS,
    R: int = 10_000,
    seed: int = DEFAULT_SEED,
    g_model: str | None = None,
    K: int = 4,
) -> pd.DataFrame:
    """E1b/E1c：分层抽样。

    by="subject" 时，预算不足"学科数 × 2"的档自动改用四大类分层（规划 E1b），
    config 里会注明；合成总体没有四大类映射，此时维持按学科。alloc="neyman"
    的 S_h 用真值，是 E1c 的上限口径（规划 E1c）。
    """
    if alloc not in ("prop", "neyman"):
        raise ValueError(f"未知的分配方式 {alloc!r}，可选 prop / neyman")
    y, N = pop.y(target), pop.N
    strata_fine = pop.strata(by, g_model=g_model, K=K)
    try:
        strata_coarse = pop.strata("category")
    except ValueError:
        strata_coarse = None
    rows = []
    for b_i, B in enumerate(budgets):
        n = int(B // C_H)
        use, strata = by, strata_fine
        if by == "subject" and n < 2 * len(strata_fine) and strata_coarse is not None:
            use, strata = "category", strata_coarse
        H = len(strata)
        if not H <= n <= N:
            print(f"E1b：B={B} 不可行（n={n}，层数 {H}，N={N}），跳过")
            continue
        N_h = np.array([len(s) for s in strata])
        W_h = N_h / N
        S_h2 = np.array([y[s].var(ddof=1) for s in strata])
        if alloc == "prop":
            n_h = samplers.allocate_proportional(N_h, n)
        else:
            n_h = samplers.allocate_neyman(N_h, np.sqrt(S_h2), n)
        # 解析方差用 oracle 的 S_h²（规划 6.5 的理论—模拟一致性对照）。
        var_theory = float(np.sum(W_h**2 * S_h2 * (1.0 / n_h - 1.0 / N_h)))
        config = f"{use}-{alloc}" + (f"-K{K}-{g_model}" if by == "g" else "")
        rng = _rng(seed, 2, b_i, K if by == "g" else 0)  # 2 = E1b/E1c
        for rep in range(R):
            idx_by = samplers.stratified(rng, strata, n_h)
            th = estimators.theta_hat_stratified(y, idx_by, W_h)
            v = estimators.var_hat_stratified(y, idx_by, W_h, N_h)
            rows.append(_record("stratified", config, B, rep, th, v, n, 0, 0.0, var_theory))
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_mfmc(
    pop: Population,
    target: str,
    aux: str,
    r: float,
    budgets=BUDGETS,
    R: int = 10_000,
    seed: int = DEFAULT_SEED,
    beta_factor: float = 1.0,
    phi: float | None = None,
) -> pd.DataFrame:
    """E2：MFMC（二值控制变量 Y_L），oracle 的 β 与分配。

    phi=None 时用 oracle 分配（规划 3.3c）；给 phi 时改用预算份额
    φ = c_L·m/B 的固定点（E2c）：m = ⌊φB/c_L⌋、n = ⌊(1−φ)B/c_H⌋，
    φ=0 退化为 SRS，m<n 的点记为不可行。
    beta_factor ≠ 1 时 β = 因子 × β*（E2c 的系数敏感性）。
    """
    y_H, y_L, N = pop.y(target), pop.y(aux), pop.N
    S_H2, S_L2 = pop.s2(target), pop.s2(aux)
    rho = pop.rho(target, aux)
    beta_star = pop.beta_star(target, aux)
    beta = beta_factor * beta_star
    c_L = r * C_H
    rows = []
    for b_i, B in enumerate(budgets):
        if phi is None:
            n, m = samplers.allocate_mfmc(B, C_H, c_L, rho, N)
            if n == 0:
                print(f"E2：B={B}、r={r}、ρ={rho:.3f} 下分配不可行（n<m），跳过")
                continue
        elif phi == 0:
            n, m = int(B // C_H), 0  # 预算全给目标模型，就是 SRS（E2c 的 φ=0 点）
        else:
            n, m = int((1 - phi) * B / C_H), int(phi * B / c_L)
            if m > N:  # 辅助模型把题库跑满了，省下的预算回流给目标模型
                m = N
                n = int((B - c_L * m) / C_H)
            if n < 1 or m < n:
                print(f"E2c：B={B}、φ={phi} 不可行（m<n），跳过")
                continue
        if m == 0:
            var_theory = S_H2 * (1.0 / n - 1.0 / N)
            rng = _rng(seed, 3, b_i, int(round(r * 1000)))
            for rep in range(R):
                idx = samplers.srs(rng, N, n)
                th = estimators.theta_hat_srs(y_H, idx)
                v = estimators.var_hat_srs(y_H, idx, N)
                rows.append(_record("mfmc", f"phi=0.0-r={r}", B, rep, th, v, n, 0, c_L, var_theory))
            continue
        if beta_factor == 1.0:
            var_theory = estimators.var_mfmc_oracle(S_H2, rho, n, m, N)
        else:
            var_theory = estimators.var_mfmc_suboptimal(S_H2, S_L2, rho, beta, beta_star, n, m, N)
        config = f"aux={aux},r={r}" + (f",phi={phi}" if phi is not None else "") + f",beta={beta_factor}"
        rng = _rng(seed, 3, b_i, int(round(r * 1000)), int(round((phi or 0) * 100)))
        for rep in range(R):
            s_n, s_m = samplers.nested_mfmc(rng, N, n, m)
            th = estimators.theta_hat_mfmc(y_H, y_L, s_n, s_m, beta)
            rows.append(_record("mfmc", config, B, rep, th, var_theory, n, m, c_L, var_theory))
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def summarize(
    records: pd.DataFrame, pop: Population, target: str, srs_records: pd.DataFrame | None = None
) -> pd.DataFrame:
    """按（方法，设置，预算）汇总公共指标（规划 6.5 的指标表）。

    VRR 和成本节省倍数需要一个同预算的 SRS 参照（同一记账口径）：把 run_srs
    的记录传给 srs_records；不传时这两列是 NaN。成本节省倍数由
    Var_SRS(B') = S_H²(c_H/B' − 1/N) 反解出 B_SRS，再除以 B。
    """
    theta, S_H2, N = pop.theta(target), pop.s2(target), pop.N
    var_srs = (
        srs_records.groupby("budget")["theta_hat"].var(ddof=1) if srs_records is not None else None
    )
    out = []
    for (method, config, budget), g in records.groupby(["method", "config", "budget"], sort=False):
        err = g["theta_hat"] - theta
        var_emp = float(g["theta_hat"].var(ddof=1))
        var_theory = float(g["var_theory"].iloc[0])
        vrr = float(var_srs.loc[budget] / var_emp) if var_srs is not None else np.nan
        b_srs = C_H / (var_emp / S_H2 + 1.0 / N)
        # 退回 SRS 之类没有自己解析方差的行：var_ratio 记 NaN 而不是除零
        var_ratio = var_emp / var_theory if var_theory and var_theory > 0 else np.nan
        out.append({
            "method": method, "config": config, "budget": budget, "repeats": len(g),
            "n": int(g["n"].iloc[0]), "m": int(g["m"].iloc[0]), "cost": float(g["cost"].iloc[0]),
            "bias": float(err.mean()), "var_emp": var_emp,
            "rmse": float(np.sqrt((err**2).mean())),
            "coverage": float(((g["ci_low"] <= theta) & (theta <= g["ci_high"])).mean()),
            "ci_width": float((g["ci_high"] - g["ci_low"]).mean()),
            "var_ratio": var_ratio, "vrr": vrr, "cost_saving": b_srs / budget,
        })
    return pd.DataFrame(out, columns=METRIC_COLUMNS)


def _write(records: pd.DataFrame, metrics: pd.DataFrame, name: str) -> None:
    ensure_dirs()
    rec_path = METRICS_DIR / f"{name}_records.parquet"
    met_path = METRICS_DIR / f"{name}_metrics.csv"
    records.to_parquet(rec_path, index=False)
    metrics.to_csv(met_path, index=False)
    print(f"\n记录：{rec_path}\n指标：{met_path}")


def _parse_budgets(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(","))


def _load_and_run_srs(args) -> tuple[Population, pd.DataFrame]:
    pop = load_population(args.table) if args.table else load_population()
    srs = run_srs(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed)
    return pop, srs


def cmd_demo(args) -> None:
    """合成总体上把 SRS、分层、MFMC 全链路跑一遍（真值表就绪前的冒烟）。"""
    rng = np.random.default_rng(args.seed)
    pop = make_synthetic(rng, N=args.N, subject_effect=args.subject_effect)
    print(f"合成总体：N={pop.N}，θ_H={pop.theta('H'):.4f}，ρ(H,L)={pop.rho('H', 'L'):.3f}")
    parts = [
        run_srs(pop, "H", budgets=args.budgets, R=args.repeats, seed=args.seed),
        run_stratified(pop, "H", "subject", budgets=args.budgets, R=args.repeats, seed=args.seed),
        run_mfmc(pop, "H", "L", r=0.05, budgets=args.budgets, R=args.repeats, seed=args.seed),
    ]
    records = pd.concat(parts, ignore_index=True)
    metrics = summarize(records, pop, "H", srs_records=parts[0])
    print("\n" + metrics.to_string(index=False))
    _write(records, metrics, "demo")


def cmd_e1a(args) -> None:
    pop, srs = _load_and_run_srs(args)
    metrics = summarize(srs, pop, args.target, srs_records=srs)
    print("\n" + metrics.to_string(index=False))
    _write(srs, metrics, "e1a")


def cmd_e1b(args) -> None:
    pop, srs = _load_and_run_srs(args)
    stratified = run_stratified(
        pop, args.target, args.by, alloc=args.alloc, budgets=args.budgets,
        R=args.repeats, seed=args.seed, g_model=args.g_model, K=args.K,
    )
    records = pd.concat([srs, stratified], ignore_index=True)
    metrics = summarize(records, pop, args.target, srs_records=srs)
    print("\n" + metrics.to_string(index=False))
    _write(records, metrics, "e1b" if args.by == "subject" else "e1c")


def cmd_e1c(args) -> None:
    """E1c：按 g 分箱分层，K × 分配方式一次跑完，写一份合并的 e1c_metrics.csv。

    各组合共用同一条 SRS 基线；config 形如 g=qwen2.5-7b-prop-K8。
    """
    pop, srs = _load_and_run_srs(args)
    parts = [srs]
    for K in args.K:
        for alloc in args.alloc:
            parts.append(run_stratified(pop, args.target, "g", alloc=alloc, budgets=args.budgets,
                                        R=args.repeats, seed=args.seed, g_model=args.g_model, K=K))
    records = pd.concat(parts, ignore_index=True)
    metrics = summarize(records, pop, args.target, srs_records=srs)
    print("\n" + metrics[metrics["method"] == "stratified"].to_string(index=False))
    _write(records, metrics, "e1c")


def true_cost_ratio(aux: str, target: str) -> float:
    """真实成本比 r = 参数量之比（规划 6.3 的成本代理）。"""
    models = load_models()
    return models[aux]["n_params"] / models[target]["n_params"]


def cmd_e2(args) -> None:
    """E2：对每个辅助模型扫 r（扫描值 ∪ 真实成本比），各写一份文件，再合并出总表。"""
    pop, srs = _load_and_run_srs(args)
    all_metrics = []
    for aux in args.aux:
        r_list = list(args.r)
        if args.add_true_cost:
            r_true = true_cost_ratio(aux, args.target)
            if not any(abs(x - r_true) < 1e-9 for x in r_list):
                r_list.append(round(r_true, 6))
        parts = [srs]
        for r in r_list:
            parts.append(run_mfmc(pop, args.target, aux, r=r, budgets=args.budgets,
                                  R=args.repeats, seed=args.seed))
        records = pd.concat(parts, ignore_index=True)
        metrics = summarize(records, pop, args.target, srs_records=srs)
        all_metrics.append(metrics)
        print(f"\n===== aux = {aux} =====")
        print(metrics[metrics["method"] == "mfmc"].to_string(index=False))
        _write(records, metrics, f"e2_{aux}")
    combined = pd.concat(all_metrics, ignore_index=True)
    combined = combined.drop_duplicates(subset=["method", "config", "budget"], keep="first")
    combined.to_csv(METRICS_DIR / "e2_metrics.csv", index=False)
    print(f"\n总表：{METRICS_DIR / 'e2_metrics.csv'}")


PHI_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # 规划 E2c
BETA_FACTORS = (0.0, 0.5, 0.8, 1.0, 1.2, 1.5)  # 规划 E2c：β* 的倍数


def cmd_e2c(args) -> None:
    """E2c：固定一组（辅助模型，r，预算），扫预算份额 φ 和 β 的倍数（规划 E2c）。

    φ = c_L·m/B 是强制的可行分配（不要求是 oracle 分配），所以 τ≥1 的区域
    也能模拟：这时每个 φ>0 的点 VRR 都小于 1，是"另一侧"的如实呈现。
    另外单独跑 β=1（不加权的朴素差分），规划要求与倍数网格并列报告。
    """
    pop, srs = _load_and_run_srs(args)
    parts = [srs]
    for phi in args.phi:
        df = run_mfmc(pop, args.target, args.aux, r=args.r, phi=phi, budgets=args.budgets,
                      R=args.repeats, seed=args.seed)
        if len(df):
            parts.append(df)
    metrics_phi = summarize(pd.concat(parts, ignore_index=True), pop, args.target, srs_records=srs)
    metrics_phi.to_csv(METRICS_DIR / "e2c_phi_metrics.csv", index=False)

    parts = [srs]
    for factor in args.beta:
        df = run_mfmc(pop, args.target, args.aux, r=args.r, beta_factor=factor, budgets=args.budgets,
                      R=args.repeats, seed=args.seed)
        if len(df):
            parts.append(df)
    # 规划 E2c 另要求 β=1：不加权的朴素差分估计量，不是 β* 的 1 倍。
    # 用 (1/β*) 作为倍数实现，config 里照实记成 beta_abs=1。
    beta_star = pop.beta_star(args.target, args.aux)
    df = run_mfmc(pop, args.target, args.aux, r=args.r, beta_factor=1.0 / beta_star,
                  budgets=args.budgets, R=args.repeats, seed=args.seed)
    if len(df):
        df["config"] = df["config"].str.replace(r"beta=[0-9.]+$", "beta_abs=1.0", regex=True)
        parts.append(df)
    metrics_beta = summarize(pd.concat(parts, ignore_index=True), pop, args.target, srs_records=srs)
    metrics_beta.to_csv(METRICS_DIR / "e2c_beta_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n===== 预算份额 φ =====")
    print(metrics_phi[metrics_phi["budget"] == args.budgets[0]].to_string(index=False))
    print("\n===== β 的倍数 =====")
    print(metrics_beta[metrics_beta["budget"] == args.budgets[0]].to_string(index=False))
    print(f"\n已写出 {METRICS_DIR / 'e2c_phi_metrics.csv'} 与 e2c_beta_metrics.csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--target", default="qwen2.5-14b", help="目标模型，真值表里的 model 名")
        p.add_argument("--table", default=None,
                       help="真值表路径；默认 data/truth_table.parquet。正式真值表就绪前"
                            "可用 data/raw/smoke_truth_table.parquet 开发（组员材料 6.4）")
        p.add_argument("--budgets", type=_parse_budgets, default=BUDGETS,
                       help="逗号分隔的预算列表（B/c_H）")
        p.add_argument("--repeats", type=int, default=10_000, help="每个设置的重复次数 R")
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)

    demo = sub.add_parser("demo", help="合成总体上冒烟全链路")
    demo.add_argument("--N", type=int, default=20_000)
    demo.add_argument("--subject-effect", dest="subject_effect", type=float, default=0.1)
    demo.add_argument("--budgets", type=_parse_budgets, default=_parse_budgets("200,800,3200"))
    demo.add_argument("--repeats", type=int, default=2_000)
    demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    demo.set_defaults(func=cmd_demo)

    e1a = sub.add_parser("e1a", help="SRS 基线（F1.1、覆盖率表）")
    common(e1a)
    e1a.set_defaults(func=cmd_e1a)

    e1b = sub.add_parser("e1b", help="分层抽样（--by g 时是 E1c）")
    common(e1b)
    e1b.add_argument("--by", choices=["subject", "g"], default="subject")
    e1b.add_argument("--alloc", choices=["prop", "neyman"], default="prop")
    e1b.add_argument("--g-model", dest="g_model", default=None, help="按 g 分箱时用哪个模型的 p_correct")
    e1b.add_argument("--K", type=int, default=4, help="按 g 分箱的箱数")
    e1b.set_defaults(func=cmd_e1b)

    e2 = sub.add_parser("e2", help="MFMC 的成本—相关性权衡")
    common(e2)
    e2.add_argument("--aux", required=True, nargs="+",
                    help="辅助模型（可给多个），真值表里的 model 名")
    e2.add_argument("--r", type=lambda t: tuple(float(x) for x in t.split(",")),
                    default=(0.5, 0.25, 0.1, 0.05, 0.02, 0.01), help="逗号分隔的成本比列表")
    e2.add_argument("--add-true-cost", dest="add_true_cost", action="store_true", default=True,
                    help="把每个辅助模型的真实成本比并入扫描列表（默认开）")
    e2.add_argument("--no-true-cost", dest="add_true_cost", action="store_false",
                    help="只跑给定的 r")
    e2.set_defaults(func=cmd_e2)

    e2c = sub.add_parser("e2c", help="E2c：预算份额 φ 与 β 倍数的敏感性（F2.3）")
    common(e2c)
    e2c.add_argument("--aux", required=True)
    e2c.add_argument("--r", type=float, required=True)
    e2c.add_argument("--phi", type=lambda t: tuple(float(x) for x in t.split(",")), default=PHI_GRID)
    e2c.add_argument("--beta", type=lambda t: tuple(float(x) for x in t.split(",")), default=BETA_FACTORS)
    e2c.set_defaults(func=cmd_e2c)

    e1c = sub.add_parser("e1c", help="E1c：按 g 分箱分层，K×分配方式一次跑完")
    common(e1c)
    e1c.add_argument("--g-model", dest="g_model", default="qwen2.5-7b",
                     help="用哪个模型的 p_correct 做 g（默认相关性最高的 7B）")
    e1c.add_argument("--K", type=lambda t: tuple(int(x) for x in t.split(",")), default=(2, 4, 8))
    e1c.add_argument("--alloc", nargs="+", choices=["prop", "neyman"], default=["prop", "neyman"])
    e1c.set_defaults(func=cmd_e1c)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
