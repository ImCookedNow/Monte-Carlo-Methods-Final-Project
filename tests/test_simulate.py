"""抽样、估计与模拟核心的单元测试。

两类检查：
- 枚举小总体的全部可能样本，验证估计量的无偏性和方差估计的期望
  （SRSWOR 下 E[v̂] = S²(1/n − 1/N) 是精确结果，规划 3.1–3.3）；
- 蒙特卡洛验证 MFMC 的解析方差（规划 3.3b）和公共指标的计算。
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from src.mfmc import estimators, samplers, simulate
from src.mfmc.population import Population, load_population, make_synthetic


def _pop(y_h, y_l=None, subjects=None):
    """手工搭一个小总体；不经过真值表。"""
    y_h = np.asarray(y_h, dtype=float)
    y_l = y_h.copy() if y_l is None else np.asarray(y_l, dtype=float)
    n = len(y_h)
    return Population(
        question_id=np.array([f"q{i}" for i in range(n)], dtype=object),
        subject=np.array(subjects if subjects else ["s"] * n, dtype=object),
        correct={"H": y_h, "L": y_l},
        p_correct={"H": np.full(n, 0.5), "L": np.full(n, 0.5)},
        N=n,
    )


# ---------- 分配 ----------


def test_largest_remainder():
    assert list(samplers.largest_remainder(np.array([3, 1, 1]), 10)) == [6, 2, 2]
    assert samplers.largest_remainder(np.array([2, 2, 2]), 5).sum() == 5
    assert list(samplers.largest_remainder(np.array([2, 2, 2]), 0)) == [0, 0, 0]
    with pytest.raises(ValueError):
        samplers.largest_remainder(np.array([1, 1, 1]), -1)


def test_allocate_proportional():
    n_h = samplers.allocate_proportional(np.array([100, 50, 10]), 7)
    assert list(n_h) == [4, 2, 1]  # 保底 1 个后余 4 个按比例：3、1、1 → 余数大的层 0 拿 1
    assert (n_h >= 1).all() and n_h.sum() == 7
    with pytest.raises(ValueError):
        samplers.allocate_proportional(np.array([1, 1, 1]), 2)


def test_allocate_neyman():
    # 方差大的层应该分到更多
    n_h = samplers.allocate_neyman(np.array([50, 50]), np.array([0.5, 0.1]), 10)
    assert n_h[0] > n_h[1] and n_h.sum() == 10


def test_allocate_mfmc():
    # 只要给出分配，就必须满足嵌套约束和预算约束
    for r in (0.01, 0.05, 0.1, 0.25, 0.5):
        for rho in (0.4, 0.6, 0.8, 0.9, 0.95):
            n, m = samplers.allocate_mfmc(1000, 1.0, r, rho, 14_000)
            if n == 0:
                continue
            assert n >= 1 and m >= n and n + r * m <= 1000 + 1e-9
    # m 超过题库时封顶 N，余下预算给 n（规划 3.3c）
    n, m = samplers.allocate_mfmc(3200, 1.0, 0.05, 0.9, 10_000)
    assert m == 10_000 and 1 <= n <= 3200 - 0.05 * 10_000 and n + 0.05 * m <= 3200 + 1e-9
    # 嵌套设计不可行（ρ² < r/(1+r)）
    assert samplers.allocate_mfmc(1000, 1.0, 0.5, 0.3, 14_000) == (0, 0)
    # ρ=0 退化为 SRS
    assert samplers.allocate_mfmc(1000, 1.0, 0.05, 0.0, 14_000) == (1000, 0)


def test_allocate_mfmc_two_thresholds():
    """嵌套可行与 MFMC 占优是两个不同的阈值，不要混为一谈。

    嵌套设计可行  ⟺ m* ≥ n* ⟺ ρ² > r/(1+r)
    MFMC 占优     ⟺ τ < 1   ⟺ ρ² > 4r/(1+r)²（规划 3.3d）
    因为 r/(1+r) < 4r/(1+r)² 恒成立（r<1），中间存在"可行但不划算"的带。
    allocate_mfmc 只按前一个判不可行：不划算的点照样要模拟出来。
    """
    for rho in (0.3, 0.55, 0.8):
        for r in (0.01, 0.05, 0.2, 0.5):
            tau = np.sqrt(1 - rho**2) + rho * np.sqrt(r)
            nested_ok = rho**2 > r / (1 + r)
            worthwhile = tau < 1
            n, m = samplers.allocate_mfmc(2000, 1.0, r, rho, 14_000)
            assert (n > 0) == nested_ok, (rho, r, n)
            if nested_ok and not worthwhile:  # 带内：可行但 VRR 应小于 1
                assert n >= 1 and m >= n
    # 一个明确的带内点：ρ=0.3、r=0.05
    n, m = samplers.allocate_mfmc(2000, 1.0, 0.05, 0.3, 14_000)
    assert n > 0 and m > n
    assert np.sqrt(1 - 0.3**2) + 0.3 * np.sqrt(0.05) > 1


def test_allocate_mfmc_matches_formula():
    """嵌套可行时返回值就是规划 3.3c 的两个公式取整，而不是别的量。"""
    rho, r, B = 0.55, 0.02, 1600
    tau = np.sqrt(1 - rho**2) + rho * np.sqrt(r)
    n, m = samplers.allocate_mfmc(B, 1.0, r, rho, 14_042)
    assert n == int(B * np.sqrt(1 - rho**2) / tau)
    assert m == int(B * rho / tau * np.sqrt(1 / r))


def test_allocate_mfmc_true_cost_ratios():
    """真实数据（E0 的 ρ 与真实成本比）落在两个阈值的什么位置：

    0.5B/1.5B/3B 嵌套可行但 τ≥1（VRR 应小于 1，要模拟）；
    7B 的 ρ²=0.30 < r/(1+r)=0.34，嵌套设计本身不可行。
    """
    e0 = {"qwen2.5-0.5b": (0.209, 0.0338), "qwen2.5-1.5b": (0.373, 0.1014),
          "qwen2.5-3b": (0.459, 0.2095), "qwen2.5-7b": (0.550, 0.5135)}
    for aux, (rho, r) in e0.items():
        n, m = samplers.allocate_mfmc(1600, 1.0, r, rho, 14_042)
        tau = np.sqrt(1 - rho**2) + rho * np.sqrt(r)
        assert tau > 1, aux  # 没有一个值得用
        if aux == "qwen2.5-7b":
            assert (n, m) == (0, 0)
        else:
            assert 0 < n <= m and n + r * m <= 1600 + 1e-9, aux


# ---------- 估计量：小总体上枚举全部样本 ----------


def test_srs_exact_mean_and_variance():
    y = np.array([0, 1, 1, 0, 1, 0.0])
    n = len(y)
    thetas, vs = [], []
    for idx in itertools.combinations(range(n), 3):
        idx = np.array(idx)
        thetas.append(estimators.theta_hat_srs(y, idx))
        vs.append(estimators.var_hat_srs(y, idx, n))
    # 无偏，且 v̂ 的期望恰好等于解析方差（SRSWOR 的经典结果）
    assert abs(np.mean(thetas) - y.mean()) < 1e-12
    assert abs(np.mean(vs) - y.var(ddof=1) * (1 / 3 - 1 / 6)) < 1e-12


def test_mfmc_unbiased_any_beta():
    y_h = np.array([0, 1, 1, 0, 1, 0.0])
    y_l = np.array([1, 1, 0, 1, 0, 1.0])
    for beta in (0.0, 0.7, 1.0, -0.3):
        vals = [
            estimators.theta_hat_mfmc(y_h, y_l, np.array(s_n), np.array(s_m), beta)
            for s_m in itertools.combinations(range(6), 4)
            for s_n in itertools.combinations(s_m, 2)
        ]
        assert abs(np.mean(vals) - y_h.mean()) < 1e-12


def test_stratified_exact_mean_and_variance():
    y = np.array([1, 0, 1, 0, 1, 1, 0.0])  # 前 4 题一层，后 3 题一层
    strata = [np.array([0, 1, 2, 3]), np.array([4, 5, 6])]
    n_h = np.array([4, 3])
    w_h = n_h / len(y)
    s_h2 = np.array([y[s].var(ddof=1) for s in strata])
    target = float(np.sum(w_h**2 * s_h2 * (1 / 2 - 1 / n_h)))
    thetas, vs = [], []
    for c1 in itertools.combinations(range(4), 2):
        for c2 in itertools.combinations(range(4, 7), 2):
            idx_by = [np.array(c1), np.array(c2)]
            thetas.append(estimators.theta_hat_stratified(y, idx_by, w_h))
            vs.append(estimators.var_hat_stratified(y, idx_by, w_h, n_h))
    assert abs(np.mean(thetas) - y.mean()) < 1e-12
    assert abs(np.mean(vs) - target) < 1e-12


# ---------- 估计量：蒙特卡洛对照解析公式 ----------


def test_mfmc_mc_variance_matches_formula():
    pop = make_synthetic(np.random.default_rng(7), N=4000)
    y_h, y_l = pop.y("H"), pop.y("L")
    s_h2, rho, beta = pop.s2("H"), pop.rho("H", "L"), pop.beta_star("H", "L")
    n, m = samplers.allocate_mfmc(800, 1.0, 0.05, rho, pop.N)
    assert 0 < n <= m
    var_theory = estimators.var_mfmc_oracle(s_h2, rho, n, m, pop.N)
    rng = np.random.default_rng(11)
    thetas = np.empty(3000)
    for rep in range(3000):
        s_n, s_m = samplers.nested_mfmc(rng, pop.N, n, m)
        thetas[rep] = estimators.theta_hat_mfmc(y_h, y_l, s_n, s_m, beta)
    assert abs(thetas.mean() - pop.theta("H")) < 4 * np.sqrt(var_theory / 3000)
    assert abs(thetas.var(ddof=1) / var_theory - 1) < 0.08  # 规划 6.5：R 大时比值接近 1


# ---------- 总体的加载与构造 ----------


def _write_table(df, path):
    df.to_parquet(path, index=False)


def _sample_table():
    rows = []
    q = [("a", 0), ("a", 1), ("b", 0), ("b", 1), ("c", 0)]
    data = {
        "H": ([1, 0, 1, 1, 0], [0.9, 0.1, 0.8, 0.7, 0.2]),
        "L": ([1, 1, 0, 1, 0], [0.5, 0.6, 0.3, 0.9, 0.1]),
    }
    for model, (correct, p) in data.items():
        for (subject, doc), c, pc in zip(q, correct, p):
            rows.append({
                "question_id": f"{subject}/{doc}", "subject": subject, "doc_id": doc,
                "model": model, "correct": c, "pred": 0, "answer": 0, "p_correct": pc,
            })
    return pd.DataFrame(rows)


def test_population_roundtrip(tmp_path):
    path = tmp_path / "truth_table.parquet"
    # 打乱行序：加载必须按（学科，题号）重新对齐
    _write_table(_sample_table().sample(frac=1, random_state=3).reset_index(drop=True), path)
    pop = load_population(path)
    assert pop.models == ("H", "L") or pop.models == ("L", "H")
    assert pop.N == 5
    assert np.array_equal(pop.y("H"), [1, 0, 1, 1, 0.0])
    assert np.array_equal(pop.y("L"), [1, 1, 0, 1, 0.0])
    assert np.allclose(pop.p("L"), [0.5, 0.6, 0.3, 0.9, 0.1])  # p_correct 跟着题目走
    assert pop.theta("H") == pytest.approx(0.6)
    assert pop.s2("H") == pytest.approx(0.3)
    assert pop.rho("H", "L") == pytest.approx(1 / 6)  # cov=0.05、两个方差都是 0.3
    assert pop.beta_star("H", "L") == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        pop.category()  # 非 MMLU 学科没有四大类映射


def test_population_rejects_bad_tables(tmp_path):
    # 重复的（题目，模型）
    df = pd.concat([_sample_table(), _sample_table().iloc[[0]]], ignore_index=True)
    _write_table(df, tmp_path / "dup.parquet")
    with pytest.raises(ValueError, match="重复"):
        load_population(tmp_path / "dup.parquet")
    # 模型间的题目集合不一致（只删 L 的 c/0 一行）
    df = _sample_table()
    drop = df[(df["question_id"] == "c/0") & (df["model"] == "L")].index
    _write_table(df.drop(drop), tmp_path / "mismatch.parquet")
    with pytest.raises(ValueError, match="不一致"):
        load_population(tmp_path / "mismatch.parquet")


def test_synthetic_matches_targets():
    pop = make_synthetic(np.random.default_rng(0), N=100_000)
    assert abs(pop.theta("L") - 0.65) < 0.005
    assert abs(pop.theta("H") - 0.8) < 0.005
    assert abs(pop.rho("H", "L") - 0.6) < 0.01
    # 学科是连续块（repeat 的产物），且 12 个都拿到了题
    assert len(set(pop.subject.tolist())) == 12
    assert np.all(pop.subject[:-1] <= pop.subject[1:])


def test_synthetic_rejects_impossible_rho():
    # p_L=0.65、p_H=0.8 时二值相关上限约 0.68（规划 3.3e）
    with pytest.raises(ValueError, match="上限"):
        make_synthetic(np.random.default_rng(0), N=1000, rho=0.7)


def test_g_bins():
    pop = make_synthetic(np.random.default_rng(3), N=1000)
    parts = pop.strata("g", g_model="L", K=4)
    assert len(parts) == 4
    sizes = [len(p) for p in parts]
    assert max(sizes) - min(sizes) <= 1
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(1000))


# ---------- runner：公共协议与指标 ----------


def test_run_srs_and_summarize():
    pop = make_synthetic(np.random.default_rng(1), N=1200)
    records = simulate.run_srs(pop, "H", budgets=(100, 400), R=2000)
    assert len(records) == 4000
    assert list(records.columns) == simulate.RECORD_COLUMNS
    metrics = simulate.summarize(records, pop, "H", srs_records=records)
    assert len(metrics) == 2
    row = metrics.set_index("budget")
    assert row.loc[400, "var_ratio"] == pytest.approx(1.0, abs=0.15)
    assert 0.85 < row.loc[400, "coverage"] <= 1.0
    assert abs(row.loc[400, "bias"]) < 0.008
    # 用自己做 SRS 参照：VRR 和成本节省倍数都是 1
    assert row.loc[400, "vrr"] == pytest.approx(1.0)
    assert row.loc[400, "cost_saving"] == pytest.approx(1.0, abs=0.1)
    assert row.loc[100, "var_emp"] > row.loc[400, "var_emp"]


def test_run_mfmc_smoke():
    pop = make_synthetic(np.random.default_rng(2), N=2500)
    records = simulate.run_mfmc(pop, "H", "L", r=0.05, budgets=(100, 400), R=600)
    assert len(records) == 1200  # 两个预算都可行
    assert (records["m"] >= records["n"]).all()
    assert (records["cost"] <= records["budget"] + 1e-9).all()
    metrics = simulate.summarize(
        records, pop, "H",
        srs_records=simulate.run_srs(pop, "H", budgets=(100, 400), R=600),
    )
    # ρ≈0.6、r=0.05 时 τ<1，理论 VRR ≈ 1.2 左右
    assert (metrics["vrr"] > 1.05).all()
    assert metrics["var_ratio"].between(0.8, 1.2).all()


def test_run_mfmc_infeasible_marked():
    pop = make_synthetic(np.random.default_rng(2), N=2500)
    records = simulate.run_mfmc(pop, "H", "L", r=0.5, budgets=(100,), R=50)
    # ρ≈0.6、r=0.5 时 τ≈0.94+0.42>1，但 m*/n* 仍可能可行；这里只要求不崩、不越预算
    if len(records):
        assert (records["cost"] <= records["budget"] + 1e-9).all()


def test_stratified_fallback_and_infeasible():
    # 三个 MMLU 学科、各 2 题。n=3 < 2×3 → 改按四大类（3 类）；n=8 > N → 不可行
    subjects = ["abstract_algebra"] * 2 + ["philosophy"] * 2 + ["sociology"] * 2
    pop = _pop([1, 0, 1, 1, 0, 1], subjects=subjects)
    rec = simulate.run_stratified(pop, "H", "subject", budgets=(3,), R=40)
    assert len(rec) == 40 and (rec["config"] == "category-prop").all()
    rec = simulate.run_stratified(pop, "H", "subject", budgets=(8,), R=40)
    assert rec.empty
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        samplers.stratified(rng, [np.array([0, 1])], np.array([3]))  # 超过层的容量
    with pytest.raises(ValueError):
        samplers.stratified(rng, [np.array([0, 1, 2])], np.array([0]))  # 每层至少 1 题


def test_demo_cli(tmp_path, monkeypatch, capsys):
    """demo 子命令全链路：合成总体 → 三个 runner → 指标 → 落盘。"""
    monkeypatch.setattr(simulate, "METRICS_DIR", tmp_path)
    simulate.main(["demo", "--repeats", "200", "--N", "1500", "--budgets", "200", "--seed", "5"])
    out = capsys.readouterr().out
    assert "合成总体" in out and "vrr" in out
    assert (tmp_path / "demo_records.parquet").exists()
    assert (tmp_path / "demo_metrics.csv").exists()


def test_cli_table_option(tmp_path, monkeypatch, capsys):
    """--table：正式真值表就绪前，B/C 用示例表开发（组员材料 6.4）。"""
    rows = []
    for sub, n in (("abstract_algebra", 20), ("philosophy", 20)):
        for i in range(n):
            rows.append({
                "question_id": f"{sub}/{i}", "subject": sub, "doc_id": i, "model": "H",
                "correct": (i % 3 == 0), "pred": 0, "answer": 0, "p_correct": 0.5,
            })
    path = tmp_path / "mini.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    monkeypatch.setattr(simulate, "METRICS_DIR", tmp_path)
    simulate.main(["e1a", "--table", str(path), "--target", "H",
                  "--budgets", "10", "--repeats", "20", "--seed", "1"])
    assert (tmp_path / "e1a_metrics.csv").exists()
    assert "bias" in capsys.readouterr().out


def test_e2_cli_one_file_per_aux(tmp_path, monkeypatch, capsys):
    """E2 的 CLI：每个辅助模型各写一份文件，再合并出 e2_metrics.csv（不互相覆盖），
    并把真实成本比并入扫描列表。"""
    rows = []
    for model, p in (("H", 0.9), ("A", 0.6), ("B", 0.6)):
        for i in range(200):
            rows.append({
                "question_id": f"s/{i}", "subject": "s", "doc_id": i, "model": model,
                "correct": int((i * 7 + ord(model[0])) % 4 != 0), "pred": 0, "answer": 0,
                "p_correct": p,
            })
    path = tmp_path / "mini.parquet"
    pd.DataFrame(rows).to_parquet(path, index=False)
    monkeypatch.setattr(simulate, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(simulate, "load_models", lambda: {
        "H": {"n_params": 14.8}, "A": {"n_params": 3.1}, "B": {"n_params": 0.5},
    })
    simulate.main(["e2", "--table", str(path), "--target", "H", "--aux", "A", "B",
                  "--r", "0.05", "--budgets", "60", "--repeats", "20", "--seed", "1"])
    for name in ("e2_A_metrics.csv", "e2_B_metrics.csv", "e2_metrics.csv"):
        assert (tmp_path / name).exists(), name
    total = pd.read_csv(tmp_path / "e2_metrics.csv")
    a = pd.read_csv(tmp_path / "e2_A_metrics.csv")
    b = pd.read_csv(tmp_path / "e2_B_metrics.csv")
    # 总表包含两个模型各自的行；SRS 行只保留一份
    assert set(total["config"]) == set(a["config"]) | set(b["config"])
    assert (total["method"] == "srs").sum() == 1
    # 真实成本比并入了扫描列表（小总体上 ρ 很低，某些档会因取整后 m<n 被判不可行，
    # 所以这里只检查跑出来的档都来自 {0.05, 3.1/14.8}）
    a_r = a[a["method"] == "mfmc"]["config"].str.extract(r"r=([0-9.]+)")[0].astype(float)
    assert len(a_r) >= 1
    assert all(np.isclose(x, 0.05) or np.isclose(x, 3.1 / 14.8) for x in a_r.unique())
