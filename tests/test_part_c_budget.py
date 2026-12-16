"""Part C: budget accounting and simulation-runner integration tests."""

import json

import numpy as np
import pandas as pd
import pytest

from src.mfmc import part_c_simulate as sim
from src.mfmc.part_c_budget import load_cost_ratios, plan_budget


def test_cost_ratios_from_models_yaml():
    r = load_cost_ratios()
    assert r["qwen2.5-14b"] == 1.0
    assert r["qwen2.5-0.5b"] == pytest.approx(0.5 / 14.8)
    assert r["qwen2.5-1.5b"] == pytest.approx(1.5 / 14.8)


def test_strict_and_amortized_n():
    r = 0.5 / 14.8
    strict = plan_budget(800, 14042, "strict", [r])
    assert strict.n == int(np.floor(800 - 14042 * r))
    assert strict.actual_cost <= 800
    amort = plan_budget(800, 14042, "amortized", [r])
    assert amort.n == 800 and amort.aux_cost == 0


def test_infeasible_reported_never_overspent():
    p = plan_budget(100, 14042, "strict", [0.5 / 14.8])
    assert not p.feasible and p.n == 0 and "infeasible" in p.reason
    for b in (100, 200, 400, 800, 1600, 3200):
        for acc in ("strict", "amortized"):
            q = plan_budget(b, 14042, acc, [0.1, 0.05], pilot_cost=20)
            assert q.n >= 0
            if q.feasible:
                assert q.actual_cost <= b + 1e-9


def test_n_one_flags_variance_unsupported():
    p = plan_budget(1.5, 10, "amortized")
    assert p.feasible and p.n == 1 and not p.variance_supported


def test_bad_accounting_rejected():
    with pytest.raises(ValueError):
        plan_budget(100, 10, "cached")


def test_missing_target_gives_clear_error():
    table = sim.make_synthetic_table(100).query("model != 'qwen2.5-14b'")
    with pytest.raises(ValueError, match="target model"):
        sim.prepare_arrays(table, "qwen2.5-14b", ["qwen2.5-0.5b"])


def test_missing_predictor_rows_not_filled():
    table = sim.make_synthetic_table(100)
    table = table.drop(table[(table.model == "qwen2.5-0.5b") & (table.doc_id == 3)].index)
    with pytest.raises(ValueError, match="missing"):
        sim.prepare_arrays(table, "qwen2.5-14b", ["qwen2.5-0.5b"])


def test_runner_on_truth_table_file(tmp_path):
    table = sim.make_synthetic_table(2000, seed=3)
    path = tmp_path / "truth_table.parquet"
    table.to_parquet(path, index=False)
    out = sim.main([
        "--truth-table", str(path), "--reps", "50", "--budgets", "50", "400",
        "--epsilons", "0.1", "1.0", "--switch-probs", "0.5", "0.9", "--out-dir", str(tmp_path / "m"),
    ])
    e5 = pd.read_csv(out["e5"])
    e1d = pd.read_csv(out["e1d"])
    for col in ["experiment", "predictor", "accounting", "budget", "epsilon", "n", "feasible", "reason",
                "bias", "emp_var", "rmse", "coverage", "mean_ci_width", "theory_var", "theory_ratio",
                "mean_ess", "vrr_vs_srs_wr_same_n", "actual_cost"]:
        assert col in e5.columns
    for col in ["a", "theory_var_finite", "coverage_naive", "coverage_bm10", "coverage_bm20", "V_B"]:
        assert col in e1d.columns
    # 3 predictors x 2 eps x 2 budgets x 2 accounting
    assert len(e5) == 24
    assert set(e5["data_source"]) == {"truth_table"}
    # strict with the 0.5b+1.5b ensemble costs 2000*(2/14.8) = 270 > 50 -> infeasible row kept
    bad = e5[(e5.budget == 50) & (e5.accounting == "strict")]
    assert len(bad) and not bad["feasible"].any()
    feas = e5[e5.feasible]
    assert (feas["actual_cost"] <= feas["budget"] + 1e-9).all()
    assert (feas["target_calls_per_rep"] == feas["n"]).all()
    meta = json.loads(out["meta"].read_text())
    assert meta["n_bank"] == 2000


def test_runner_reproducible(tmp_path):
    args = ["--synthetic", "--synthetic-n", "1000", "--reps", "20", "--budgets", "200",
            "--experiments", "e5", "--accounting", "amortized"]
    a = pd.read_csv(sim.main(args + ["--out-dir", str(tmp_path / "a")])["e5"])
    b = pd.read_csv(sim.main(args + ["--out-dir", str(tmp_path / "b")])["e5"])
    pd.testing.assert_frame_equal(a, b)
    assert set(a["data_source"]) == {"synthetic"}
