"""Part C simulation runner for E5 (residual IS) and E1d (antithetic Markov chain).

Run from the repository root:

    # Synthetic data (works now, no truth table needed). Results are labelled "synthetic".
    python -m src.mfmc.part_c_simulate --synthetic --reps 500

    # Real merged truth table, once A has built data/truth_table.parquet:
    python -m src.mfmc.part_c_simulate --reps 10000

Writes tidy per-configuration summaries to results/metrics/part_c_<source>_e5.csv
and part_c_<source>_e1d.csv (plus a JSON with the run settings). Infeasible
budget rows are kept with feasible=False and a reason.

Estimators only see target outcomes through TargetAccessor.observe(idx). The
full target array is used separately for oracle reference values (truth,
theoretical variances), which are reported in their own columns.
"""

from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import part_c_antithetic as amc
from . import part_c_importance as imp
from . import part_c_oracle as oracle
from .part_c_budget import ACCOUNTING_MODES, TARGET_MODEL, load_cost_ratios, plan_budget

DEFAULT_TRUTH_TABLE = config.DATA_DIR / "truth_table.parquet"
DEFAULT_BUDGETS = (100, 200, 400, 800, 1600, 3200)
DEFAULT_EPSILONS = (0.05, 0.1, 0.2, 0.5, 1.0)
DEFAULT_SWITCH_PROBS = (0.5, 0.75, 0.9, 0.99)
CHEAP_DEFAULTS = ("qwen2.5-0.5b", "qwen2.5-1.5b")
Z95 = imp.Z95


# ---------------------------------------------------------------- data


class TargetAccessor:
    """Gives estimators target labels only for requested indices and counts the calls."""

    def __init__(self, y: np.ndarray):
        self._y = np.asarray(y, dtype=np.float64)
        self.calls = 0

    def observe(self, idx) -> np.ndarray:
        idx = np.asarray(idx)
        self.calls += idx.size
        return self._y[idx]


def make_synthetic_table(n_bank: int = 14042, seed: int = config.DEFAULT_SEED, target: str = TARGET_MODEL) -> pd.DataFrame:
    """Long-format table with the truth-table columns, filled with SYNTHETIC numbers.

    A latent difficulty drives the target's correctness and two noisy cheap
    predictors. Used only to exercise the pipeline before real data exists.
    """
    rng = config.make_rng(seed)
    d = rng.standard_normal(n_bank)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    p_target = sig(1.0 + 1.6 * d)
    cheap = {
        CHEAP_DEFAULTS[0]: sig(-0.8 + 0.8 * d + 0.9 * rng.standard_normal(n_bank)),
        CHEAP_DEFAULTS[1]: sig(-0.3 + 1.1 * d + 0.7 * rng.standard_normal(n_bank)),
    }
    qid = [f"synthetic/{i}" for i in range(n_bank)]
    frames = []
    for model, p in [(target, p_target), *cheap.items()]:
        frames.append(
            pd.DataFrame(
                {
                    "question_id": qid,
                    "subject": "synthetic",
                    "doc_id": np.arange(n_bank),
                    "model": model,
                    "correct": (rng.random(n_bank) < p).astype("int8"),
                    "p_correct": p,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def prepare_arrays(table: pd.DataFrame, target: str, predictor_specs: list[str]) -> dict:
    """Align models by question_id. A spec 'm1+m2' is the mean of their p_correct."""
    if table.duplicated(["question_id", "model"]).any():
        raise ValueError("truth table has duplicate (question_id, model) rows")
    if target not in set(table["model"]):
        raise ValueError(
            f"target model {target!r} not in truth table (models: {sorted(table['model'].unique())}). "
            "Wait for the merged truth table, or use --synthetic."
        )
    wide_y = table.pivot(index="question_id", columns="model", values="correct")
    wide_p = table.pivot(index="question_id", columns="model", values="p_correct")
    ids = wide_y.index[wide_y[target].notna()]
    y = wide_y.loc[ids, target].to_numpy(np.float64)
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("target 'correct' must be 0/1")

    predictors = {}
    for spec in predictor_specs:
        parts = spec.split("+")
        missing = [m for m in parts if m not in wide_p.columns]
        if missing:
            raise ValueError(f"predictor models {missing} not in truth table")
        block = wide_p.loc[ids, parts]
        if block.isna().any().any():
            raise ValueError(f"predictor {spec!r} is missing p_correct for some target questions (never filled)")
        predictors[spec] = {"g": block.to_numpy(np.float64).mean(axis=1), "models": parts}
    return {"question_ids": np.asarray(ids), "y": y, "predictors": predictors}


def seed_for(base_seed: int, config_id: str) -> int:
    """Deterministic per-configuration seed (no Python hash randomisation)."""
    ss = np.random.SeedSequence([base_seed, zlib.crc32(config_id.encode())])
    return int(ss.generate_state(1)[0])


# ---------------------------------------------------------------- experiments


def _common_metrics(theta, truth):
    err = theta - truth
    return {
        "mean_theta_hat": float(theta.mean()),
        "bias": float(err.mean()),
        "emp_var": float(theta.var(ddof=1)) if theta.size > 1 else np.nan,
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def _coverage(theta, var, truth):
    ok = np.isfinite(var)
    if not ok.any():
        return np.nan, np.nan
    half = Z95 * np.sqrt(var[ok])
    cover = np.abs(theta[ok] - truth) <= half
    return float(cover.mean()), float((2 * half).mean())


def run_e5(data, args, cost_ratios, source) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    y = data["y"]
    N = y.size
    truth = float(y.mean())
    rows, reps_out = [], []
    for spec, pred in data["predictors"].items():
        g = pred["g"]
        aux = [cost_ratios[m] for m in pred["models"]]
        pstats = oracle.predictor_stats(y, g)
        for eps in args.epsilons:
            q = imp.importance_probabilities(g, eps)
            for budget in args.budgets:
                for acc in args.accounting:
                    plan = plan_budget(budget, N, acc, aux)
                    cid = f"e5|{spec}|eps={eps}|B={budget}|{acc}"
                    row = {
                        "experiment": "E5", "method": "residual_is", "data_source": source, "config_id": cid,
                        "predictor": spec, "accounting": acc, "budget": budget, "cost_ratio": sum(aux),
                        "epsilon": eps, **{k: v for k, v in asdict(plan).items() if k not in ("budget", "accounting")},
                        "truth": truth, "n_bank": N, **pstats, "reps": 0,
                    }
                    if not plan.feasible:
                        rows.append(row)
                        continue
                    seed = seed_for(args.seed, cid)
                    rng = config.make_rng(seed)
                    accessor = TargetAccessor(y)
                    parts = []
                    for start in range(0, args.reps, args.chunk):
                        r = min(args.chunk, args.reps - start)
                        idx = imp.draw_indices(q, plan.n, rng, reps=r)
                        parts.append(imp.estimate_from_sample(g, q, idx, accessor.observe(idx)))
                    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                    n = plan.n
                    theory = oracle.is_variance(y, g, q, n)
                    srs_wr = oracle.srs_variance_wr(y, n)
                    srs_wor_budget = oracle.srs_variance_wor(y, min(int(budget), N))
                    cov, width = _coverage(res["theta_hat"], res["var_hat"], truth)
                    m = _common_metrics(res["theta_hat"], truth)
                    row.update(
                        seed=seed, reps=args.reps, **m, mean_var_hat=float(np.nanmean(res["var_hat"])),
                        coverage=cov, mean_ci_width=width, theory_var=theory,
                        theory_ratio=m["emp_var"] / theory if theory > 0 else np.nan,
                        mean_ess=float(res["ess"].mean()), mean_ess_over_n=float(res["ess"].mean() / n),
                        max_weight=float(1.0 / (N * q.min())),
                        srs_wr_var_same_n=srs_wr, srs_wor_var_same_budget=srs_wor_budget,
                        vrr_vs_srs_wr_same_n=srs_wr / m["emp_var"] if m["emp_var"] > 0 else np.nan,
                        mse_ratio_srs_wor_same_budget=srs_wor_budget / m["rmse"] ** 2 if m["rmse"] > 0 else np.nan,
                        theory_vrr_vs_srs_wr_same_n=srs_wr / theory if theory > 0 else np.nan,
                        target_calls_per_rep=accessor.calls // args.reps,
                    )
                    rows.append(row)
                    if args.save_replicates:
                        reps_out.append(pd.DataFrame({"config_id": cid, "replicate": np.arange(args.reps), **res}))
    return pd.DataFrame(rows), reps_out


def run_e1d(data, args, cost_ratios, source) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    y = data["y"]
    N = y.size
    truth = float(y.mean())
    rows, reps_out = [], []
    for spec, pred in data["predictors"].items():
        groups = amc.split_by_predictor(pred["g"], data["question_ids"])
        stats = oracle.amc_group_stats(y, groups)
        aux = [cost_ratios[m] for m in pred["models"]]
        for a in args.switch_probs:
            for budget in args.budgets:
                for acc in args.accounting:
                    plan = plan_budget(budget, N, acc, aux)
                    cid = f"e1d|{spec}|a={a}|B={budget}|{acc}"
                    row = {
                        "experiment": "E1d", "method": "antithetic_mc", "data_source": source, "config_id": cid,
                        "predictor": spec, "accounting": acc, "budget": budget, "cost_ratio": sum(aux), "a": a,
                        **{k: v for k, v in asdict(plan).items() if k not in ("budget", "accounting")},
                        "truth": truth, "n_bank": N, "reps": 0, **stats,
                    }
                    if not plan.feasible:
                        rows.append(row)
                        continue
                    seed = seed_for(args.seed, cid)
                    rng = config.make_rng(seed)
                    accessor = TargetAccessor(y)
                    parts = []
                    for start in range(0, args.reps, args.chunk):
                        r = min(args.chunk, args.reps - start)
                        idx, _ = amc.antithetic_indices(groups, plan.n, a, rng, reps=r)
                        parts.append(amc.estimate_from_sample(accessor.observe(idx), args.batches))
                    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
                    n = plan.n
                    th_fin = oracle.amc_variance_finite(y, groups, a, n)
                    th_asy = oracle.amc_variance_asymptotic(y, groups, a, n)
                    srs_wr = oracle.srs_variance_wr(y, n)
                    m = _common_metrics(res["theta_hat"], truth)
                    row.update(
                        seed=seed, reps=args.reps, **m, theory_var_finite=th_fin, theory_var_asymptotic=th_asy,
                        theory_ratio=m["emp_var"] / th_fin if th_fin > 0 else np.nan,
                        srs_wr_var_same_n=srs_wr,
                        vrr_vs_srs_wr_same_n=srs_wr / m["emp_var"] if m["emp_var"] > 0 else np.nan,
                        theory_vrr_vs_srs_wr_same_n=srs_wr / th_fin if th_fin > 0 else np.nan,
                        target_calls_per_rep=accessor.calls // args.reps,
                    )
                    for key in ["var_naive"] + [f"var_bm{b}" for b in args.batches]:
                        cov, width = _coverage(res["theta_hat"], res[key], truth)
                        tag = key.removeprefix("var_")
                        row[f"mean_var_{tag}"] = float(np.nanmean(res[key])) if np.isfinite(res[key]).any() else np.nan
                        row[f"coverage_{tag}"] = cov
                        row[f"mean_ci_width_{tag}"] = width
                    rows.append(row)
                    if args.save_replicates:
                        reps_out.append(pd.DataFrame({"config_id": cid, "replicate": np.arange(args.reps), **res}))
    return pd.DataFrame(rows), reps_out


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Part C simulations: E5 residual IS and E1d antithetic Markov chain.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--truth-table", type=Path, default=DEFAULT_TRUTH_TABLE, help="merged long-format truth table")
    src.add_argument("--synthetic", action="store_true", help="use a synthetic bank (pipeline check, not results)")
    p.add_argument("--synthetic-n", type=int, default=14042)
    p.add_argument("--target", default=TARGET_MODEL)
    p.add_argument("--predictors", nargs="+", default=None,
                   help="cheap predictors; 'm1+m2' = mean of their p_correct (default: 0.5b, 1.5b, 0.5b+1.5b)")
    p.add_argument("--experiments", nargs="+", default=["e5", "e1d"], choices=["e5", "e1d"])
    p.add_argument("--budgets", nargs="+", type=float, default=list(DEFAULT_BUDGETS))
    p.add_argument("--epsilons", nargs="+", type=float, default=list(DEFAULT_EPSILONS))
    p.add_argument("--switch-probs", nargs="+", type=float, default=list(DEFAULT_SWITCH_PROBS))
    p.add_argument("--accounting", nargs="+", default=list(ACCOUNTING_MODES), choices=list(ACCOUNTING_MODES))
    p.add_argument("--cost-ratio", type=float, default=None,
                   help="override every cheap model's cost ratio c_L/c_H (cost-ratio sweep); default from models.yaml")
    p.add_argument("--batches", nargs="+", type=int, default=[10, 20], help="batch counts for AMC batch means")
    p.add_argument("--reps", type=int, default=500, help="Monte Carlo repetitions (use 10000 for final results)")
    p.add_argument("--chunk", type=int, default=500, help="replicates simulated per vectorised chunk")
    p.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    p.add_argument("--out-dir", type=Path, default=config.METRICS_DIR)
    p.add_argument("--tag", default="", help="extra label added to output file names")
    p.add_argument("--save-replicates", action="store_true", help="also write replicate-level parquet")
    return p


def main(argv: list[str] | None = None) -> dict[str, Path]:
    args = build_parser().parse_args(argv)
    if args.reps < 2:
        raise SystemExit("--reps must be at least 2")
    if args.synthetic:
        table, source = make_synthetic_table(args.synthetic_n, args.seed, args.target), "synthetic"
    else:
        if not args.truth_table.exists():
            raise SystemExit(f"{args.truth_table} not found. Run with --synthetic until A builds the truth table.")
        table, source = pd.read_parquet(args.truth_table), "truth_table"

    specs = args.predictors
    if specs is None:
        present = [m for m in CHEAP_DEFAULTS if m in set(table["model"])]
        specs = present + (["+".join(present)] if len(present) > 1 else [])
        if not specs:
            raise SystemExit("no default cheap models in the table; pass --predictors")
    data = prepare_arrays(table, args.target, specs)

    cost_ratios = load_cost_ratios(args.target)
    if args.cost_ratio is not None:
        cost_ratios = {k: args.cost_ratio for k in cost_ratios}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"part_c_{source}{'_' + args.tag if args.tag else ''}"
    written = {}
    runners = {"e5": run_e5, "e1d": run_e1d}
    for exp in args.experiments:
        summary, reps = runners[exp](data, args, cost_ratios, source)
        path = args.out_dir / f"{stem}_{exp}.csv"
        summary.to_csv(path, index=False)
        written[exp] = path
        print(f"{exp}: {len(summary)} configurations ({int(summary['feasible'].sum())} feasible) -> {path}")
        if reps:
            rpath = args.out_dir / f"{stem}_{exp}_replicates.parquet"
            pd.concat(reps, ignore_index=True).to_parquet(rpath, index=False)
            written[f"{exp}_replicates"] = rpath

    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    meta.update(data_source=source, n_bank=int(data["y"].size), predictors=specs, cost_ratios=cost_ratios)
    meta_path = args.out_dir / f"{stem}_run.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    written["meta"] = meta_path
    return written


if __name__ == "__main__":
    main()
