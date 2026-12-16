# Part C code (Brian): residual importance sampling (E5) and antithetic Markov chain (E1d)

Branch `v1`. Only new files; nothing in `collect.py` / `config.py` was changed.

| File | What it does |
|---|---|
| `src/mfmc/part_c_importance.py` | E5 estimator: proposal `q` (sqrt(g(1-g)) mixed with uniform by epsilon), with-replacement draws, residual IS estimate, variance (ddof=1), 95% CI, ESS |
| `src/mfmc/part_c_antithetic.py` | E1d: split bank at the median of g (ties by question id), two-state switching chain, naive and batch-means variances |
| `src/mfmc/part_c_budget.py` | Strict vs amortized budgets. Cost ratios from `configs/models.yaml` (e.g. 0.5/14.8). Infeasible budgets come back with a reason |
| `src/mfmc/part_c_oracle.py` | Theory values that use the full truth (exact IS variance, AMC finite-n and asymptotic variance, SRS variances). Only for checking, never used by estimators |
| `src/mfmc/part_c_simulate.py` | Runs the E5 and E1d grids and writes tidy CSVs to `results/metrics/` |
| `tests/test_part_c_*.py` | Unit tests from plan section 10.4 |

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
- Figures (F5.1, F5.2, T5.1, F1.2) and the B-calibrated predictor / pilot split are not done yet.
