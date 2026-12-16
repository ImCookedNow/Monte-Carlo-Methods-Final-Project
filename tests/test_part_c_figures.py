"""Part C figures/table (F5.1, F5.2, T5.1, F1.2): smoke tests on a tiny synthetic run."""

import numpy as np
import pandas as pd
import pytest

from src.mfmc import part_c_figures as figs
from src.mfmc import part_c_oracle as oracle


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("partc")
    metrics, figures = root / "metrics", root / "figures"
    written = figs.main([
        "--synthetic", "--simulate", "--metrics-dir", str(metrics), "--figures-dir", str(figures),
        "--formats", "png", "--f51-budgets", "20", "200", "--f12-budget", "200",
        # passed through to part_c_simulate
        "--synthetic-n", "600", "--reps", "30", "--budgets", "20", "60", "200",
        "--epsilons", "0.1", "1.0", "--switch-probs", "0.5", "0.9", "--cost-ratio", "0.05",
    ])
    return written, metrics


def test_all_outputs_written(run):
    written, _ = run
    for key in ("F5.1", "F5.2", "T5.1", "F1.2", "notes"):
        assert key in written
        for p in written[key]:
            assert p.exists() and p.stat().st_size > 0
    assert all("synthetic" in p.name for ps in written.values() for p in ps)


def test_t51_keeps_infeasible_rows(run):
    _, metrics = run
    t = pd.read_csv(metrics / "part_c_synthetic_T5_1.csv")
    e5 = pd.read_csv(metrics / "part_c_synthetic_e5.csv")
    assert len(t) == len(e5)
    assert (~t["feasible"]).any()  # strict, B=20 < 600 * 0.05 cheap-model cost
    ok = t[t["feasible"]]
    assert ok["coverage"].between(0, 1).all()
    assert (ok["mean_ess_over_n"] <= 1 + 1e-9).all()
    md = (metrics / "part_c_synthetic_T5_1.md").read_text()
    assert "SYNTHETIC" in md and "infeasible" in md


def test_notes_flag_synthetic(run):
    _, metrics = run
    assert "SYNTHETIC" in (metrics / "part_c_synthetic_figure_notes.md").read_text()


def test_missing_columns_give_clear_error():
    with pytest.raises(ValueError, match="re-run part_c_simulate"):
        figs.fig_f51(pd.DataFrame({"predictor": ["x"]}))


def test_real_mode_without_csv_exits(tmp_path):
    with pytest.raises(SystemExit):
        figs.main(["--metrics-dir", str(tmp_path), "--figures-dir", str(tmp_path)])


def test_predictor_stats():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    s = oracle.predictor_stats(y, y * 0.5 + 0.25)
    assert np.isclose(s["rho_y_g"], 1.0) and np.isclose(s["pop_var_y"], 0.25)


def test_mfmc_reference_values():
    # Amortized: cheap mean known exactly, Var = s^2 (1 - rho^2) / B
    m = oracle.mfmc_two_fidelity_variance(0.2, 0.6, 400, 0.03, 14042, "amortized")
    assert np.isclose(m["var"], 0.2 * (1 - 0.36) / 400)
    # Strict, rho = 0: no help, only cost: Var = s^2 / m1 with m1 = B / (1 + w)
    m = oracle.mfmc_two_fidelity_variance(0.2, 0.0, 400, 0.03, 14042, "strict")
    assert np.isclose(m["var"], 0.2 * 1.03 / 400)
    # Strict, optimal m2 exceeds a small bank -> cheap model on the whole bank, rest to target calls
    m = oracle.mfmc_two_fidelity_variance(0.2, 0.999, 20, 0.5, 30, "strict")
    assert m["m2"] == 30 and np.isclose(m["m1"], 5) and np.isclose(m["var"], 0.2 * (1 - 0.999**2) / 5)
    # Strict, budget too small for one target call -> infeasible, never a negative sample size
    m = oracle.mfmc_two_fidelity_variance(0.2, 0.999, 20, 1.0, 30, "strict")
    assert not m["feasible"] and np.isnan(m["var"])
