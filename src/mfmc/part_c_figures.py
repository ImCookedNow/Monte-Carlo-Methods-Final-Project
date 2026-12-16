"""Part C figures and table: F5.1, F5.2, T5.1 (E5 residual IS) and F1.2 (E1d antithetic chain).

Everything is drawn from the summary CSVs that part_c_simulate writes, never from
hand-entered numbers. Run from the repository root:

    # Now (no truth table yet): simulate on synthetic data, then draw. Every figure is
    # stamped "SYNTHETIC DATA" so it cannot be mistaken for a result.
    python -m src.mfmc.part_c_figures --synthetic --simulate --reps 500

    # Later, once A has built data/truth_table.parquet:
    python -m src.mfmc.part_c_figures --simulate --reps 10000

    # Redraw from CSVs that already exist (no simulation):
    python -m src.mfmc.part_c_figures --synthetic

Outputs go to results/figures/part_c_<source>_{F5_1,F5_2,F1_2}.{png,pdf} and
results/metrics/part_c_<source>_T5_1.{csv,md}, plus part_c_<source>_figure_notes.md,
a plain-language summary generated from the same numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (laptops, servers, CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from . import part_c_oracle as oracle  # noqa: E402

# Categorical slots (fixed order, validated palette) + neutrals for baselines/theory.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, BASE = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
ACC_ORDER = ["strict", "amortized"]
ACC_LABEL = {
    "strict": "strict (cheap-model calls on the whole bank are paid for)",
    "amortized": "amortized (cheap-model predictions treated as free)",
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 9.5,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200,
})


# ---------------------------------------------------------------- helpers


def _colors(keys) -> dict:
    keys = list(dict.fromkeys(keys))
    if len(keys) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series per figure, got {len(keys)}; pass fewer --predictors")
    return {k: SERIES[i] for i, k in enumerate(keys)}


def _stamp(fig, source: str):
    if source == "synthetic":
        fig.text(0.5, 0.5, "SYNTHETIC DATA\npipeline check, not results", ha="center", va="center",
                 fontsize=34, color="#d0d0d0", alpha=0.45, rotation=20, zorder=0, fontweight="bold")


def _vrr_se(vrr, reps):
    """Approximate Monte Carlo standard error of a variance ratio estimated from R replicates."""
    reps = np.asarray(reps, dtype=float)
    return np.asarray(vrr, dtype=float) * np.sqrt(2.0 / np.maximum(reps - 1.0, 1.0))


def _save(fig, out_dir: Path, name: str, formats) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_dir / f"{name}.{fmt}"
        fig.savefig(p, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def _check_cols(df: pd.DataFrame, cols, what: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what} CSV is missing columns {missing}; re-run part_c_simulate (or use --simulate)")


def load_summaries(metrics_dir: Path, source: str, tag: str = "") -> dict[str, pd.DataFrame]:
    stem = f"part_c_{source}{'_' + tag if tag else ''}"
    out = {}
    for exp in ("e5", "e1d"):
        p = metrics_dir / f"{stem}_{exp}.csv"
        if p.exists():
            out[exp] = pd.read_csv(p)
    if not out:
        raise SystemExit(f"no {stem}_e5.csv / _e1d.csv in {metrics_dir}. Add --simulate to create them.")
    return out


# ---------------------------------------------------------------- F5.1


def fig_f51(e5: pd.DataFrame, budgets=None):
    """VRR (vs SRS with replacement at the same n) against epsilon. Rows: accounting; columns: budget."""
    _check_cols(e5, ["predictor", "epsilon", "budget", "accounting", "feasible", "reason",
                     "vrr_vs_srs_wr_same_n", "theory_vrr_vs_srs_wr_same_n", "reps"], "E5")
    budgets = sorted(e5["budget"].unique()) if budgets is None else [float(b) for b in budgets]
    accs = [a for a in ACC_ORDER if a in set(e5["accounting"])]
    preds = list(dict.fromkeys(e5["predictor"]))
    col = _colors(preds)
    fig, axes = plt.subplots(len(accs), len(budgets), figsize=(2.9 * len(budgets) + 0.6, 2.5 * len(accs) + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    eps_ticks = sorted(e5["epsilon"].unique())
    for i, acc in enumerate(accs):
        for j, b in enumerate(budgets):
            ax = axes[i, j]
            ax.axhline(1.0, color=BASE, lw=1, ls=":", zorder=1)
            sub = e5[(e5["accounting"] == acc) & np.isclose(e5["budget"], b)]
            infeasible = []
            for p in preds:
                d = sub[sub["predictor"] == p].sort_values("epsilon")
                ok = d[d["feasible"].astype(bool)]
                if ok.empty:
                    if not d.empty:
                        infeasible.append(p)
                    continue
                ax.plot(ok["epsilon"], ok["theory_vrr_vs_srs_wr_same_n"], ls="--", lw=1.4, color=col[p], zorder=2)
                ax.errorbar(ok["epsilon"], ok["vrr_vs_srs_wr_same_n"],
                            yerr=2 * _vrr_se(ok["vrr_vs_srs_wr_same_n"], ok["reps"]),
                            fmt="o", color=col[p], ms=5, mec="white", mew=1, elinewidth=1, capsize=0, zorder=3)
            if infeasible:
                ax.text(0.5, 0.5, "infeasible:\n" + "\n".join(infeasible) + "\n(budget < cheap-model cost)",
                        transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color=INK2,
                        bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.3"))
            n_vals = sub.loc[sub["feasible"].astype(bool), "n"]
            n_txt = f", n = {int(n_vals.iloc[0])}" if n_vals.nunique() == 1 else ""
            ax.set_title(f"{acc}, B = {b:g}{n_txt}", color=INK)
            ax.set_xscale("log")
            ax.set_xticks(eps_ticks)
            ax.set_xticklabels([f"{e:g}" for e in eps_ticks])
            ax.minorticks_off()
            if i == len(accs) - 1:
                ax.set_xlabel("epsilon (share of uniform sampling)")
            if j == 0:
                ax.set_ylabel("VRR vs simple random sampling")
    handles = [plt.Line2D([], [], color=col[p], marker="o", ls="none", mec="white", label=p) for p in preds]
    handles += [plt.Line2D([], [], color=INK2, marker="o", ls="none", label="simulated (bars = ±2 MC s.e.)"),
                plt.Line2D([], [], color=INK2, ls="--", lw=1.4, label="theory (exact IS variance)"),
                plt.Line2D([], [], color=BASE, ls=":", lw=1, label="VRR = 1 (no gain)")]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("F5.1  Residual importance sampling: variance reduction vs epsilon (same number of 14B calls n)",
                 color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.08 + 0.02 * (len(handles) > 4), 1, 0.96))
    return fig


# ---------------------------------------------------------------- T5.1


T51_COLS = ["predictor", "accounting", "budget", "epsilon", "n", "feasible", "coverage", "mean_ess",
            "mean_ess_over_n", "rmse", "mean_ci_width"]


def table_t51(e5: pd.DataFrame) -> pd.DataFrame:
    """Coverage, mean ESS, ESS/n and n by predictor, accounting, budget and epsilon."""
    _check_cols(e5, ["predictor", "accounting", "budget", "epsilon", "n", "feasible"], "E5")
    t = e5.copy()
    for c in T51_COLS:
        if c not in t.columns:
            t[c] = np.nan
    t["accounting"] = pd.Categorical(t["accounting"], [a for a in ACC_ORDER if a in set(t["accounting"])])
    t = t[T51_COLS].sort_values(["predictor", "accounting", "budget", "epsilon"]).reset_index(drop=True)
    t["accounting"] = t["accounting"].astype(str)
    return t


def t51_markdown(t: pd.DataFrame, source: str) -> str:
    lines = [f"# T5.1 Residual importance sampling diagnostics ({source})", ""]
    if source == "synthetic":
        lines += ["> SYNTHETIC DATA: pipeline check, not results.", ""]
    lines += ["Coverage = share of 95% intervals that contained the true accuracy (target 0.95). "
              "ESS = effective sample size from the importance weights; ESS/n near 1 means the weights are even.", ""]
    hdr = ["predictor", "accounting", "budget B", "epsilon", "n (14B calls)", "coverage", "mean ESS", "ESS/n", "RMSE"]
    lines += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for _, r in t.iterrows():
        if not bool(r["feasible"]):
            vals = [r["predictor"], r["accounting"], f"{r['budget']:g}", f"{r['epsilon']:g}", "infeasible", "", "", "", ""]
        else:
            vals = [r["predictor"], r["accounting"], f"{r['budget']:g}", f"{r['epsilon']:g}", f"{int(r['n'])}",
                    f"{r['coverage']:.3f}", f"{r['mean_ess']:.1f}", f"{r['mean_ess_over_n']:.3f}", f"{r['rmse']:.4f}"]
        lines.append("| " + " | ".join(str(v) for v in vals) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- F5.2


def mfmc_reference(e5: pd.DataFrame) -> pd.DataFrame:
    """Two-fidelity MFMC theory RMSE (oracle rho, optimal alpha) per predictor/accounting/budget."""
    _check_cols(e5, ["pop_var_y", "rho_y_g", "n_bank", "cost_ratio"], "E5")
    rows = []
    for (p, acc, b), d in e5.groupby(["predictor", "accounting", "budget"]):
        r = d.iloc[0]
        m = oracle.mfmc_two_fidelity_variance(r["pop_var_y"], r["rho_y_g"], b, r["cost_ratio"], int(r["n_bank"]), acc)
        rows.append({"predictor": p, "accounting": acc, "budget": b, "rmse": np.sqrt(m["var"]) if m["feasible"] else np.nan,
                     "m1": m["m1"], "m2": m["m2"], "feasible": m["feasible"]})
    return pd.DataFrame(rows)


def srs_reference(e5: pd.DataFrame) -> pd.DataFrame:
    """SRS without replacement, n = min(B, N) 14B calls, no cheap model: exact RMSE."""
    _check_cols(e5, ["pop_var_y", "n_bank"], "E5")
    r0 = e5.iloc[0]
    N, s2 = int(r0["n_bank"]), float(r0["pop_var_y"]) * r0["n_bank"] / (r0["n_bank"] - 1)
    b = np.array(sorted(e5["budget"].unique()), dtype=float)
    n = np.minimum(np.floor(b), N)
    return pd.DataFrame({"budget": b, "rmse": np.sqrt(s2 * (1.0 / n - 1.0 / N))})


def fig_f52(e5: pd.DataFrame, epsilons=None, baselines: pd.DataFrame | None = None):
    """RMSE vs budget: residual IS (several epsilon incl. 1.0) vs SRS and MFMC. Rows: predictor; cols: accounting."""
    _check_cols(e5, ["predictor", "epsilon", "budget", "accounting", "feasible", "rmse"], "E5")
    all_eps = sorted(e5["epsilon"].unique())
    if epsilons is None:
        epsilons = [e for e in (0.1, 0.5, 1.0) if e in all_eps] or all_eps
    epsilons = sorted(float(e) for e in epsilons)
    preds = list(dict.fromkeys(e5["predictor"]))
    accs = [a for a in ACC_ORDER if a in set(e5["accounting"])]
    col = _colors(epsilons)
    srs, mfmc = srs_reference(e5), mfmc_reference(e5)
    fig, axes = plt.subplots(len(preds), len(accs), figsize=(4.6 * len(accs) + 0.4, 2.9 * len(preds) + 1.0),
                             sharex=True, sharey=True, squeeze=False)
    for i, p in enumerate(preds):
        for j, acc in enumerate(accs):
            ax = axes[i, j]
            ax.plot(srs["budget"], srs["rmse"], color=BASE, lw=2, label="SRS (no cheap model)", zorder=2)
            mf = mfmc[(mfmc["predictor"] == p) & (mfmc["accounting"] == acc)].sort_values("budget")
            ax.plot(mf["budget"], mf["rmse"], color=INK, lw=1.4, ls="--", label="MFMC, same cheap model (theory)", zorder=2)
            infeasible_b = set()
            for e in epsilons:
                d = e5[(e5["predictor"] == p) & (e5["accounting"] == acc) & np.isclose(e5["epsilon"], e)].sort_values("budget")
                ok = d[d["feasible"].astype(bool)]
                infeasible_b |= set(d.loc[~d["feasible"].astype(bool), "budget"])
                lab = f"residual IS, eps = {e:g}" + (" (= uniform difference est.)" if np.isclose(e, 1.0) else "")
                ax.plot(ok["budget"], ok["rmse"], color=col[e], marker="o", ms=5, mec="white", mew=1, label=lab, zorder=3)
            if baselines is not None and not baselines.empty:
                bl = baselines[(baselines["accounting"] == acc)
                               & (baselines["predictor"].isin([p, "", "*"]) if "predictor" in baselines else True)]
                for k, (meth, d) in enumerate(bl.groupby("method")):
                    d = d.sort_values("budget")
                    ax.plot(d["budget"], d["rmse"], color=INK2, lw=1.2, ls=[":", "-."][k % 2], marker="s", ms=4,
                            label=f"{meth} (team result)", zorder=2)
            for b in sorted(infeasible_b):
                ax.plot(b, 0.0, marker="x", color=INK2, ms=7, mew=1.6, transform=ax.get_xaxis_transform(),
                        clip_on=False, zorder=4)
            if infeasible_b:
                ax.text(0.02, 0.05, "x = IS infeasible at this budget", transform=ax.transAxes, fontsize=7.5, color=INK2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(f"{p}  |  {acc}", color=INK)
            bt = sorted(e5["budget"].unique())
            ax.set_xticks(bt)
            ax.set_xticklabels([f"{b:g}" for b in bt])
            ax.minorticks_off()
            if i == len(preds) - 1:
                ax.set_xlabel("total budget B (in 14B-call units)")
            if j == 0:
                ax.set_ylabel("RMSE of accuracy estimate")
    h, l = axes[0, 0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("F5.2  RMSE vs budget: residual IS vs simple random sampling and MFMC (lower is better)",
                 color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.04 + 0.025 * ((len(uniq) + 1) // 2), 1, 0.97))
    return fig


# ---------------------------------------------------------------- F1.2


def fig_f12(e1d: pd.DataFrame, budget=None, accounting="amortized", coverage_predictor=None):
    """Left: VRR vs switch probability a (simulated points, analytical curve). Right: CI coverage, naive vs batch means."""
    _check_cols(e1d, ["predictor", "a", "budget", "accounting", "feasible", "V_W", "V_B", "n",
                      "vrr_vs_srs_wr_same_n", "theory_vrr_vs_srs_wr_same_n", "reps", "coverage_naive"], "E1d")
    sub = e1d[(e1d["accounting"] == accounting) & e1d["feasible"].astype(bool)]
    if sub.empty:
        raise ValueError(f"no feasible E1d rows for accounting={accounting!r}")
    if budget is None:
        budget = 800.0 if np.isclose(sub["budget"], 800).any() else float(sub["budget"].max())
    sub = sub[np.isclose(sub["budget"], float(budget))]
    if sub.empty:
        raise ValueError(f"no feasible E1d rows at budget {budget} ({accounting})")
    preds = list(dict.fromkeys(sub["predictor"]))
    col = _colors(preds)
    n = int(sub["n"].iloc[0])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    grid_a = np.linspace(0.5, 0.995, 200)
    ax.axhline(1.0, color=BASE, lw=1, ls=":")
    pred_handles = []
    for p in preds:
        d = sub[sub["predictor"] == p].sort_values("a")
        vw, vb = float(d["V_W"].iloc[0]), float(d["V_B"].iloc[0])
        ax.plot(grid_a, (vw + vb) / (vw + (1 - grid_a) / grid_a * vb), color=col[p], lw=1.6, zorder=2)
        ax.plot(d["a"], d["theory_vrr_vs_srs_wr_same_n"], ls="none", marker="D", ms=5, mfc="white", mec=col[p],
                mew=1.4, zorder=3)
        ax.errorbar(d["a"], d["vrr_vs_srs_wr_same_n"], yerr=2 * _vrr_se(d["vrr_vs_srs_wr_same_n"], d["reps"]),
                    fmt="o", color=col[p], ms=5, mec="white", mew=1, elinewidth=1, capsize=0, zorder=4)
        pred_handles.append(plt.Line2D([], [], color=col[p], lw=1.6, marker="o", mec="white",
                                        label=f"{p} (split explains {100 * vb / (vw + vb):.0f}% of variance)"))
    ax.set_xlim(0.48, 1.0)
    ax.set_xlabel("switch probability a  (0.5 = ordinary random sampling)")
    ax.set_ylabel("VRR vs simple random sampling (same n)")
    ax.set_title(f"Variance reduction ({accounting}, B = {budget:g}, n = {n})", color=INK)
    handles = [plt.Line2D([], [], color=INK2, marker="o", ls="none", label="simulated (±2 MC s.e.)"),
               plt.Line2D([], [], color=INK2, lw=1.6, label="analytical, large n (proposal formula)"),
               plt.Line2D([], [], color=INK2, marker="D", mfc="white", ls="none", label=f"analytical, exact for n = {n}")]
    ax.legend(handles=pred_handles + handles, loc="upper left", fontsize=7)
    ax.set_ylim(top=ax.get_ylim()[1] + 0.25 * (ax.get_ylim()[1] - ax.get_ylim()[0]))

    cp = coverage_predictor or max(preds, key=lambda p: float(sub.loc[sub["predictor"] == p, "V_B"].iloc[0]))
    d = sub[sub["predictor"] == cp].sort_values("a")
    ax2.axhline(0.95, color=BASE, lw=1, ls=":")
    cov_cols = ["coverage_naive"] + sorted(c for c in d.columns if c.startswith("coverage_bm"))
    styles = [dict(color=INK, ls="-", marker="o"), dict(color=INK2, ls="--", marker="s"), dict(color=BASE, ls="-.", marker="^")]
    for k, c in enumerate(cov_cols):
        lab = "naive (assumes independent draws)" if c == "coverage_naive" else f"batch means, {c.removeprefix('coverage_bm')} batches"
        ax2.plot(d["a"], d[c], ms=5, lw=1.6, label=lab, **styles[k % len(styles)])
    ax2.set_xlim(0.48, 1.0)
    lo = float(np.nanmin(d[cov_cols].to_numpy()))
    ax2.set_ylim(min(0.85, lo - 0.02), 1.005)
    ax2.set_xlabel("switch probability a")
    ax2.set_ylabel("95% CI coverage")
    ax2.set_title(f"Interval coverage, predictor {cp}", color=INK)
    ax2.legend(loc="lower left", fontsize=7.5)
    fig.suptitle("F1.2  Antithetic Markov chain: variance reduction and interval coverage vs switch probability",
                 color=INK, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 0.97, 0.94))
    return fig


# ---------------------------------------------------------------- notes


def figure_notes(data: dict[str, pd.DataFrame], source: str) -> str:
    """Plain-language bullet summary computed from the same CSVs as the figures."""
    out = [f"# Part C figure notes ({source})", ""]
    if source == "synthetic":
        out += ["> SYNTHETIC DATA. These sentences describe made-up data and only show the code works. "
                "Do not quote them as results.", ""]
    e5 = data.get("e5")
    if e5 is not None:
        ok = e5[e5["feasible"].astype(bool)]
        out.append("## E5 residual importance sampling")
        for p, d in ok.groupby("predictor", sort=False):
            by_eps = d.groupby("epsilon")[["theory_vrr_vs_srs_wr_same_n", "vrr_vs_srs_wr_same_n"]].mean()
            best_eps = by_eps["theory_vrr_vs_srs_wr_same_n"].idxmax()
            best = by_eps.loc[best_eps]
            unif = by_eps.loc[1.0] if 1.0 in by_eps.index else None
            unif_txt = (f"; uniform residual (epsilon = 1) gives {unif['theory_vrr_vs_srs_wr_same_n']:.2f}x "
                        f"(simulated {unif['vrr_vs_srs_wr_same_n']:.2f}x)") if unif is not None else ""
            out.append(f"- **{p}**: best epsilon by theory is {best_eps:g}, which cuts variance by "
                       f"{best['theory_vrr_vs_srs_wr_same_n']:.2f}x (simulated {best['vrr_vs_srs_wr_same_n']:.2f}x) "
                       f"versus plain random sampling with the same number of 14B calls{unif_txt}. Correlation "
                       f"between this predictor and the 14B answers: {d['rho_y_g'].iloc[0]:.2f}.")
            if "coverage" in d:
                out.append(f"  - 95% interval coverage ranges {d['coverage'].min():.3f} to {d['coverage'].max():.3f}; "
                           f"ESS/n ranges {d['mean_ess_over_n'].min():.2f} to {d['mean_ess_over_n'].max():.2f}.")
        bad = e5[~e5["feasible"].astype(bool)]
        for p, d in bad.groupby("predictor", sort=False):
            out.append(f"- {p} is infeasible under strict accounting at budgets "
                       f"{', '.join(f'{b:g}' for b in sorted(d['budget'].unique()))}: running the cheap model on "
                       f"every question already costs {d['aux_cost'].iloc[0]:.0f} 14B-call units.")
        out.append("")
    e1d = data.get("e1d")
    if e1d is not None:
        ok = e1d[e1d["feasible"].astype(bool)]
        out.append("## E1d antithetic Markov chain")
        for p, d in ok.groupby("predictor", sort=False):
            hi = d[np.isclose(d["a"], d["a"].max())]
            share = d["V_B"].iloc[0] / (d["V_W"].iloc[0] + d["V_B"].iloc[0])
            out.append(f"- **{p}**: the easy/hard split explains {100 * share:.0f}% of the answer variance, so the "
                       f"best possible gain is about {1 / (1 - share):.2f}x. At a = {d['a'].max():g} the simulated gain "
                       f"is {hi['vrr_vs_srs_wr_same_n'].mean():.2f}x (theory {hi['theory_vrr_vs_srs_wr_same_n'].mean():.2f}x).")
            if "coverage_naive" in d:
                bm = [c for c in d.columns if c.startswith("coverage_bm")]
                bm_txt = ", ".join(f"{c.removeprefix('coverage_')} {hi[c].mean():.3f}" for c in bm)
                out.append(f"  - Coverage at a = {d['a'].max():g}: naive {hi['coverage_naive'].mean():.3f}"
                           + (f", {bm_txt}" if bm_txt else "") + " (target 0.95). The naive interval ignores "
                             "that consecutive draws are negatively correlated, so it tends to be too wide "
                             "(coverage above 0.95) when switching is strong; batch means try to correct that.")
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Part C figures F5.1, F5.2, F1.2 and table T5.1 from part_c_simulate CSVs.")
    p.add_argument("--synthetic", action="store_true", help="use the synthetic run (default: real truth table run)")
    p.add_argument("--simulate", action="store_true",
                   help="run part_c_simulate first; unknown options (e.g. --reps, --predictors) are passed to it")
    p.add_argument("--tag", default="", help="same --tag that was given to part_c_simulate")
    p.add_argument("--metrics-dir", type=Path, default=config.METRICS_DIR)
    p.add_argument("--figures-dir", type=Path, default=config.FIGURES_DIR)
    p.add_argument("--formats", nargs="+", default=["png", "pdf"])
    p.add_argument("--f51-budgets", nargs="+", type=float, default=[400, 3200],
                   help="budgets shown as columns in F5.1 (default 400 3200)")
    p.add_argument("--f52-epsilons", nargs="+", type=float, default=None, help="epsilons drawn in F5.2 (default 0.1 0.5 1)")
    p.add_argument("--f12-budget", type=float, default=None, help="budget for F1.2 (default 800)")
    p.add_argument("--f12-accounting", default="amortized", choices=ACC_ORDER)
    p.add_argument("--baselines-csv", type=Path, default=None,
                   help="optional team results to overlay on F5.2: columns method, accounting, budget, rmse[, predictor]")
    return p


def main(argv: list[str] | None = None) -> dict[str, list[Path]]:
    args, passthrough = build_parser().parse_known_args(argv)
    source = "synthetic" if args.synthetic else "truth_table"
    if args.simulate:
        from . import part_c_simulate

        sim_argv = (["--synthetic"] if args.synthetic else []) + (["--tag", args.tag] if args.tag else [])
        sim_argv += ["--out-dir", str(args.metrics_dir)] + passthrough
        part_c_simulate.main(sim_argv)
    elif passthrough:
        raise SystemExit(f"unrecognised options {passthrough} (simulation options need --simulate)")

    data = load_summaries(args.metrics_dir, source, args.tag)
    stem = f"part_c_{source}{'_' + args.tag if args.tag else ''}"
    written: dict[str, list[Path]] = {}
    if "e5" in data:
        e5 = data["e5"]
        f51_b = [b for b in args.f51_budgets if np.isclose(e5["budget"], b).any()] or sorted(e5["budget"].unique())[-1:]
        fig = fig_f51(e5, f51_b)
        _stamp(fig, source)
        written["F5.1"] = _save(fig, args.figures_dir, f"{stem}_F5_1", args.formats)
        baselines = pd.read_csv(args.baselines_csv) if args.baselines_csv else None
        fig = fig_f52(e5, args.f52_epsilons, baselines)
        _stamp(fig, source)
        written["F5.2"] = _save(fig, args.figures_dir, f"{stem}_F5_2", args.formats)
        t = table_t51(e5)
        args.metrics_dir.mkdir(parents=True, exist_ok=True)
        csv_p, md_p = args.metrics_dir / f"{stem}_T5_1.csv", args.metrics_dir / f"{stem}_T5_1.md"
        t.assign(data_source=source).to_csv(csv_p, index=False)
        md_p.write_text(t51_markdown(t, source), encoding="utf-8")
        written["T5.1"] = [csv_p, md_p]
    if "e1d" in data:
        fig = fig_f12(data["e1d"], args.f12_budget, args.f12_accounting)
        _stamp(fig, source)
        written["F1.2"] = _save(fig, args.figures_dir, f"{stem}_F1_2", args.formats)
    notes = args.metrics_dir / f"{stem}_figure_notes.md"
    notes.write_text(figure_notes(data, source), encoding="utf-8")
    written["notes"] = [notes]
    for k, ps in written.items():
        print(f"{k}: " + ", ".join(str(p) for p in ps))
    return written


if __name__ == "__main__":
    main()
