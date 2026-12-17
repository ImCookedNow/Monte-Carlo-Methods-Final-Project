# Part C code (Brian): residual importance sampling (E5) and antithetic Markov chain (E1d)

Branch `v1`. Only new files; nothing in `collect.py` / `config.py` was changed.

| File | What it does |
|---|---|
| `src/mfmc/part_c_importance.py` | E5 estimator: proposal `q` (sqrt(g(1-g)) mixed with uniform by epsilon), with-replacement draws, residual IS estimate, variance (ddof=1), 95% CI, ESS |
| `src/mfmc/part_c_antithetic.py` | E1d: split bank at the median of g (ties by question id), two-state switching chain, naive and batch-means variances |
| `src/mfmc/part_c_budget.py` | Strict vs amortized budgets. Cost ratios from `configs/models.yaml` (e.g. 0.5/14.8). Infeasible budgets come back with a reason |
| `src/mfmc/part_c_oracle.py` | Theory values that use the full truth (exact IS variance, AMC finite-n and asymptotic variance, SRS variances). Only for checking, never used by estimators |
| `src/mfmc/part_c_simulate.py` | Runs the E5 and E1d grids and writes tidy CSVs to `results/metrics/` |
| `src/mfmc/part_c_figures.py` | Draws F5.1, F5.2, F1.2 and writes table T5.1 from the summary CSVs, plus plain-language notes |
| `tests/test_part_c_*.py` | Unit tests from plan section 10.4, plus figure/table smoke tests |

## Get it and run it

```bash
git fetch origin
git checkout v1            # first time: git checkout -b v1 origin/v1
pip install -r requirements.txt pyyaml pytest   # if your env lacks them
python -m pytest           # all tests should pass
```

Before the real truth table exists (synthetic data, a pipeline check, NOT results):

```bash
python -m src.mfmc.part_c_simulate --synthetic --reps 500
```

Once A has built `data/truth_table.parquet` (must contain `qwen2.5-14b`):

```bash
python -m src.mfmc.part_c_simulate --reps 500      # quick check
python -m src.mfmc.part_c_simulate --reps 10000    # final numbers
```

Useful options: `--predictors qwen2.5-0.5b qwen2.5-0.5b+qwen2.5-1.5b` (`+` = mean of p_correct),
`--experiments e5` or `e1d`, `--budgets 200 800 3200`, `--accounting strict`, `--cost-ratio 0.05`
(cost-ratio sweep), `--save-replicates`, `--tag name`. `python -m src.mfmc.part_c_simulate --help` lists all.

## Output

`results/metrics/part_c_<synthetic|truth_table>_e5.csv`, `..._e1d.csv`, and `..._run.json` (settings).
One row per configuration. Key columns: `feasible`, `reason`, `n`, `actual_cost`, `bias`, `emp_var`, `rmse`,
`coverage`, `mean_ci_width`, `theory_var` / `theory_var_finite`, `theory_ratio` (should be near 1),
`mean_ess_over_n` (E5), `coverage_naive` / `coverage_bm10` / `coverage_bm20` (E1d),
`vrr_vs_srs_wr_same_n` (SRS with replacement at the same n divided by the method's variance).

## Notes

- Strict: n = floor(B - N * sum of cheap cost ratios). Amortized: n = floor(B). With N = 14042 and 0.5B,
  strict budgets of 100/200/400 are infeasible; those rows are kept with `feasible=False`.
- Estimates are not clipped to [0, 1]; CIs are plain normal intervals.
- AMC needs an even bank (MMLU test has 14042). An odd bank raises an error rather than using wrong weights.
- Batch means use n // b draws per batch and rescale to the full n; the leftover draws only count in the mean.
- The B-calibrated predictor / pilot split is not done yet.

## Figures and table (F5.1, F5.2, T5.1, F1.2)

```bash
# Now, synthetic data (every figure is stamped "SYNTHETIC DATA"):
python -m src.mfmc.part_c_figures --synthetic --simulate --reps 500

# Later, real truth table (same command without --synthetic):
python -m src.mfmc.part_c_figures --simulate --reps 10000

# Redraw from existing CSVs only (fast, no simulation):
python -m src.mfmc.part_c_figures --synthetic
```

`--simulate` runs `part_c_simulate` first and passes on any of its options (`--reps`, `--predictors`,
`--budgets`, ...). CPU only: 500 reps take about 15 s, 10000 reps about 5 min.

| Output | What it shows |
|---|---|
| `results/figures/part_c_<source>_F5_1.png/.pdf` | Variance reduction of residual IS vs plain random sampling (same number of 14B calls) against epsilon. One colour per predictor; dots = simulated (±2 MC s.e.), dashed = exact theory. Rows strict/amortized, columns budgets (`--f51-budgets`, default 400 3200). Infeasible panels say so. |
| `results/figures/part_c_<source>_F5_2.png/.pdf` | RMSE vs budget (log-log) for residual IS at epsilon 0.1, 0.5, 1 (`--f52-epsilons`), against SRS without replacement (exact) and two-fidelity MFMC with the same cheap model (theory curve, oracle correlation). Rows predictors, columns strict/amortized. x on the axis = IS infeasible at that budget. |
| `results/metrics/part_c_<source>_T5_1.csv/.md` | Coverage, mean ESS, ESS/n, n and RMSE for every predictor x accounting x budget x epsilon; infeasible rows kept. |
| `results/figures/part_c_<source>_F1_2.png/.pdf` | Left: variance reduction of the antithetic chain vs switch probability a (dots simulated, line = proposal's large-n formula, diamonds = exact finite-n). Right: 95% CI coverage of naive vs batch-means variance. Default amortized, B=800 (`--f12-budget`, `--f12-accounting`). |
| `results/metrics/part_c_<source>_figure_notes.md` | Auto-written plain-language summary of the numbers in the figures. |

The MFMC curve in F5.2 is a theory reference, not A's simulation. When A has MFMC/SRS results, save them as a CSV
with columns `method, accounting, budget, rmse` (optional `predictor`) and add `--baselines-csv path.csv`
to overlay them.

## Walkthrough notebook

`notebooks/part_c_walkthrough.ipynb` explains Part C step by step with plain-language notes: load the truth
table, check the helper, one plain random sample, one residual IS run, one Markov-chain run, 5000 repeats,
epsilon and switch-probability sweeps, budgets, RMSE vs budget, and (optional) the full figures pipeline.
Until 14B results exist it uses `qwen2.5-1.5b` as a stand-in target and `qwen2.5-0.5b` as the helper; if
`data/truth_table.parquet` is missing it falls back to synthetic data and says so. Runs in about 15 s on CPU.

```bash
pip install jupyterlab ipykernel     # once, inside the project env
jupyter lab notebooks/part_c_walkthrough.ipynb
```
