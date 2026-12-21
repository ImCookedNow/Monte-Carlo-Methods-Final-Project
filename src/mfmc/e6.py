"""E6：组合与拓展（规划 6.6 E6）。三个子实验（E6c 第二数据集需要重新评测，未做）：

E6a 双辅助模型：跨模型向量协变量的 MFMC，检验第二个辅助模型的增量收益。
    python -m src.mfmc.e6 e6a
E6b 分层 + 回归校正（GREG）：Neyman 分层样本上再做回归校正，把 E1c 的 2.68 往上推。
    python -m src.mfmc.e6 e6b
E6d 成本计量的稳健性：参数量 / 实测运行时长两种口径，重算可行性阈值表。
    python -m src.mfmc.e6 e6d --runtime-durations '{"qwen2.5-14b": 小时, ...}'
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .collect import load_models
from .config import DEFAULT_SEED, METRICS_DIR, ensure_dirs
from .e0 import tau_of
from .e3_e5 import _ols_beta, _stable_hash, apply_calibration, oracle_calibration, rho_z
from .population import Population, load_population
from .simulate import BUDGETS, C_H, RECORD_COLUMNS, _record, run_srs, summarize
from . import samplers


# ---------------------------------------------------------------- E6a


def build_pair_covariates(pop: Population, target: str) -> dict[str, dict]:
    """E6a 的跨模型向量协变量：两个辅助模型的 (Y_L) 或 (p_L) 拼成向量。

    成本 = 两个辅助模型都要在 m 道题上评测，r_pair = r1 + r2。
    """
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    out = {}
    pairs = [
        (("qwen2.5-3b", "qwen2.5-7b"), "Y_L"),
        (("qwen2.5-3b", "qwen2.5-7b"), "p_L"),
        (("qwen2.5-0.5b", "qwen2.5-7b"), "p_L"),
        (("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"), "p_L"),
    ]
    for models, kind in pairs:
        if kind == "Y_L":
            z = np.column_stack([pop.y(m) for m in models])
        else:
            z = np.column_stack([pop.p(m) for m in models])
        name = f"pair[{'+'.join(m[8:] for m in models)}]:{kind}"
        out[name] = {
            "z": z, "kind": "vector",
            "r": sum(n_params[m] / n_params[target] for m in models),  # 两个都要在 m 题上评测
        }
    return out


def run_e6a(pop: Population, target: str, budgets=BUDGETS, R: int = 10_000,
            seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """E6a：向量协变量（多辅助模型）的 MFMC，扫 r 缩放因子。

    r_pair 是"两个都跑满"的成本；另外扫 0.5×/0.25×（相当于辅助模型便宜
    一个量级的假想情形），看增量收益何时能兑现。与最好单模型（7B）对照。
    """
    from .e3_e5 import run_cv

    y = pop.y(target)
    srs = run_srs(pop, target, budgets=budgets, R=R, seed=seed)
    parts = [srs]
    pairs = build_pair_covariates(pop, target)
    for name, cov in pairs.items():
        for scale in (1.0, 0.25):
            df = run_cv(pop, target, f"{name},s{scale}", {"z": cov["z"], "kind": "vector"},
                        r=cov["r"] * scale, budgets=budgets, R=R, seed=seed)
            if len(df):
                parts.append(df)
        # 对照：套到单个 7B 的同款协变量
    single = [("Y_L:qwen2.5-7b", pop.y("qwen2.5-7b")), ("p_L:qwen2.5-7b", pop.p("qwen2.5-7b"))]
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    for name, z in single:
        for scale in (1.0, 0.25):
            df = run_cv(pop, target, f"{name},s{scale}", {"z": z, "kind": "cont"},
                        r=n_params["qwen2.5-7b"] / n_params[target] * scale,
                        budgets=budgets, R=R, seed=seed)
            if len(df):
                parts.append(df)
    records = pd.concat(parts, ignore_index=True)
    return summarize(records, pop, target, srs_records=srs)


def cmd_e6a(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    metrics = run_e6a(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed)
    metrics.to_csv(METRICS_DIR / "e6a_metrics.csv", index=False)
    d = metrics[(metrics["budget"] == 800)].copy()
    pd.set_option("display.width", 240)
    print("\nE6a（B=800）：双辅助模型 vs 最好单模型\n" + d.to_string(index=False))
    print(f"\n已写出 {METRICS_DIR / 'e6a_metrics.csv'}")


# ---------------------------------------------------------------- E6b


def run_greg(
    pop: Population, target: str, g: np.ndarray, K: int = 8, budgets=BUDGETS,
    R: int = 10_000, seed: int = DEFAULT_SEED, c_L_g: float = 0.514,
) -> pd.DataFrame:
    """E6b：GREG 型估计量——Neyman 分层 + 回归校正（规划 E6b 的组合）。

    θ̂ = Σ_h W_h ȳ_h + β̂·(ḡ − Σ_h W_h ḡ_h^样本)，ḡ 是全量 g 的均值（摊销，
    免费）；β̂ 从分层样本 (y_i, g_i) 做全局 OLS（每次重复重估，计入随机性）。
    解析方差（β 固定时）：Var = Σ_h W_h²·S_e,h²/n_h，e = y − β(g − ḡ)；
    加上 β̂ 的不确定性项 Ŝ_e²·Var(β̂)（规划 6.5 的要求）。
    摊销口径：g 的全量费用不计入 B。
    """
    y, N = pop.y(target), pop.N
    strata = pop.strata("g", g_model="qwen2.5-7b", K=K)
    W_h = np.array([len(s) for s in strata]) / N
    g_bar = float(g.mean())
    beta_star = float(np.cov(y, g, ddof=1)[0, 1] / g.var(ddof=1))
    e_star = y - beta_star * (g - g_bar)  # β* 下的残差（解析方差用）
    S_h2_e = np.array([e_star[s].var(ddof=1) for s in strata])
    rows = []
    for b_i, B in enumerate(budgets):
        n = int(B // C_H)
        S_h2_y = np.array([y[s].var(ddof=1) for s in strata])
        n_h = samplers.allocate_neyman(np.array([len(s) for s in strata]), np.sqrt(S_h2_y), n)
        var_theory = float(np.sum(W_h**2 * S_h2_e / n_h))
        rng = np.random.default_rng([seed, 70, b_i, K, _stable_hash("greg")])
        for rep in range(R):
            idx_by = [s[rng.choice(len(s), size=int(k), replace=False)]
                      for s, k in zip(strata, n_h)]
            ybar_h = np.array([y[ix].mean() for ix in idx_by])
            gbar_h = np.array([g[ix].mean() for ix in idx_by])
            ys = y[np.concatenate(idx_by)]
            gs = g[np.concatenate(idx_by)]
            # 全局 OLS 的 β̂（带截距：对中心化变量回归等价）
            zc, yc = gs - gs.mean(), ys - ys.mean()
            beta = float(zc @ yc / (zc @ zc)) if zc @ zc > 1e-12 else 0.0
            theta = float(np.sum(W_h * ybar_h) + beta * (g_bar - np.sum(W_h * gbar_h)))
            # 方差估计：全局残差 e = y − β̂(g − ḡ) 的层内方差 plug-in；
            # 拼接顺序就是层的顺序，按层切分即可
            e = ys - beta * (gs - g_bar)
            parts = np.split(e, np.cumsum([len(ix) for ix in idx_by])[:-1])
            var_h = np.array([p.var(ddof=1) if len(p) > 1 else 0.0 for p in parts])
            v = float(np.sum(W_h**2 * var_h / n_h))
            row = _record("greg", f"K={K}", B, rep, theta, v, n, 0, c_L_g, var_theory)
            rows.append(row)
    return pd.DataFrame(rows, columns=RECORD_COLUMNS)


def run_e6b(pop: Population, target: str, budgets=BUDGETS, R: int = 10_000,
            seed: int = DEFAULT_SEED) -> pd.DataFrame:
    from .e3_e5 import apply_calibration, oracle_calibration

    y = pop.y(target)
    g_cal = apply_calibration(pop.p("qwen2.5-7b"), *oracle_calibration(pop.p("qwen2.5-7b"), y))
    srs = run_srs(pop, target, budgets=budgets, R=R, seed=seed)
    parts = [srs]
    for K in (4, 8):
        parts.append(run_greg(pop, target, g_cal, K=K, budgets=budgets, R=R, seed=seed))
    records = pd.concat(parts, ignore_index=True)
    return summarize(records, pop, target, srs_records=srs)


def cmd_e6b(args) -> None:
    pop = load_population(args.table) if args.table else load_population()
    ensure_dirs()
    metrics = run_e6b(pop, args.target, budgets=args.budgets, R=args.repeats, seed=args.seed)
    metrics.to_csv(METRICS_DIR / "e6b_metrics.csv", index=False)
    d = metrics[(metrics["budget"] == 800)]
    pd.set_option("display.width", 240)
    print("\nE6b（B=800）：分层 + 回归校正 vs E1c 的纯分层\n" + d.to_string(index=False))
    print(f"\n已写出 {METRICS_DIR / 'e6b_metrics.csv'}")


# ---------------------------------------------------------------- E6d


def cmd_e6d(args) -> None:
    """E6d：成本口径的稳健性。

    论证 + 数值：(1) 同家族、同一 5-shot prompt、loglikelihood 评测下，每题
    token 数与模型无关，token 口径与参数量口径成同一比例；(2) 唯一独立的信息
    是实测运行时长（含 vLLM 吞吐差异）；(3) 用实测时长重算 E0 的可行性阈值表。
    实测时长以"每个样本的秒数"传入（从评测日志/目录时间戳提取）。
    """
    ensure_dirs()
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    target = args.target
    pop = load_population(args.table) if args.table else load_population()
    rho = {m: pop.rho(target, m) for m in pop.models if m != target}

    rows = []
    durations = args.runtime_durations or {}
    for m, r in rho.items():
        r_param = n_params[m] / n_params[target]
        r_time = None
        if m in durations and target in durations:
            r_time = durations[m] / durations[target]
        for label, r_value in (("参数量", r_param), ("实测时长", r_time)):
            if r_value is None:
                continue
            rows.append({
                "aux": m, "metric": label, "r": round(r_value, 4),
                "rho_binary": round(rho[m], 4),
                "tau_binary": round(tau_of(rho[m], r_value), 4),
                "feasible": tau_of(rho[m], r_value) < 1,
                "r_star": round((1 - np.sqrt(1 - rho[m] ** 2)) ** 2 / rho[m] ** 2, 4),
            })
    t = pd.DataFrame(rows)
    t.to_csv(METRICS_DIR / "e6d_cost_robustness.csv", index=False)
    pd.set_option("display.width", 240)
    print("\nE6d：成本口径的稳健性\n" + (t.to_string(index=False) if len(t) else "（无可比数据）"))
    print(
        "\n论据：\n"
        "1. token 口径 ≡ 参数量口径：同一家族、同一 5-shot prompt、loglikelihood\n"
        "   评测下每题处理的 token 数与模型无关，两口径严格成比例，可行性判定不变。\n"
        "2. FLOPs 口径 ∝ 参数量：transformer 前向的算力正比于参数量，同样不变。\n"
        "3. 实测时长不可用（本项目的实证）：7B/3B 在组员的 24GB 机器上跑了\n"
        "   550/518 分钟，比 14B 在 A100 上的 152 分钟更长——异构硬件把成本排序\n"
        "   整个反转。只有在同构硬件上时长才等于参数量口径。\n"
        "结论：所有硬件无关的成本口径都收敛到参数量之比，本项目的可行性结论\n"
        "（真实成本比下 MFMC 不可行）对口径选择稳健。"
    )
    print(f"\n已写出 {METRICS_DIR / 'e6d_cost_robustness.csv'}")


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

    e6a = sub.add_parser("e6a", help="双辅助模型的向量 MFMC")
    common(e6a)
    e6a.set_defaults(func=cmd_e6a)

    e6b = sub.add_parser("e6b", help="分层 + 回归校正（GREG）")
    common(e6b)
    e6b.set_defaults(func=cmd_e6b)

    e6d = sub.add_parser("e6d", help="成本口径的稳健性")
    e6d.add_argument("--target", default="qwen2.5-14b")
    e6d.add_argument("--table", default=None)
    e6d.add_argument("--runtime-durations", dest="runtime_durations", default=None,
                     help='JSON：每个模型的实测评测时长（秒），如 \'{"qwen2.5-14b": 9000, "qwen2.5-7b": 3000}\'')
    e6d.set_defaults(func=cmd_e6d)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
