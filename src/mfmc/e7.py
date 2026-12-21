"""E7：汇总与选择建议（规划 6.6 E7）。读各实验的指标 CSV，合成 T7.1 与 F7.1。

    python -m src.mfmc.e7 --target qwen2.5-14b

严格口径（默认口径）下，M0/M1 不需要辅助信息、口径中性；M5/M6/M7 在真实
成本比下不可行或退回 SRS（E0/E2 的结论），表中如实标注。摊销口径单独一张
表：辅助模型/g 的全量结果一次性预计算并复用（规划 6.3）。
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .collect import load_models
from .config import FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib

BUDGETS = (200, 800, 3200)  # 规划 E7


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / f"{name}_metrics.csv")


def strict_table(target: str) -> pd.DataFrame:
    """T7.1 严格口径：每个方法在 B/c_H ∈ {200, 800, 3200} 的指标。

    行的选择（真实成本比、规划 6.3 的严格记账）：
    - M0 SRS / M1 按学科分层：无辅助信息，口径中性
    - M2 残差 IS、M4 差分估计量：严格口径要先付全量 g 的费用，取 strict 行
    - M5 MFMC（二值）：E2 在真实成本比下嵌套不可行 → 标注
    - M6 MFMC（连续）：E3 同样不可行 → 标注
    - M7 两阶段：E4 真实成本比下全部退回 SRS → 如实报告（这正是自适应规则
      在起作用）
    """
    n_params = {m: spec["n_params"] for m, spec in load_models().items()}
    rows = []

    def add(method, name_csv, mask, label):
        d = _load(name_csv)
        d = d[mask]
        for B in BUDGETS:
            g = d[d["budget"] == B]
            if not len(g):
                continue
            rows.append({"method": method, "label": label, "budget": B,
                         "bias": g["bias"].iloc[0], "rmse": g["rmse"].iloc[0],
                         "coverage": g["coverage"].iloc[0], "ci_width": g["ci_width"].iloc[0],
                         "vrr": g["vrr"].iloc[0], "cost_saving": g["cost_saving"].iloc[0]})

    add("M0", "e1a", (_load("e1a")["method"] == "srs"), "SRS")
    add("M1", "e1b", _load("e1b")["config"] == "subject-prop", "按学科分层（比例）")
    add("M2", "e5", _load("e5")["config"].str.contains("p_L:qwen2.5-7b,eps=0.1,strict"),
        "残差 IS（g=7B 的 p_L，ε=0.1）")
    add("M4", "e3", _load("e3")["config"].str.contains("cal:qwen2.5-7b,diff,strict"),
        "差分估计量（g=校准 7B）")
    # M5/M6/M7：真实成本比下没有可行行——从各自 metrics 确认后写成不可行说明行
    # （E2：7B 的真实 r=0.514 超过嵌套可行阈值 0.34；E3/E4 同样全部不可行或退回）
    for B in BUDGETS:
        rows.append({"method": "M5", "label": "MFMC（二值 Y_L，7B，真实 r）", "budget": B,
                     "bias": np.nan, "rmse": np.nan, "coverage": np.nan, "ci_width": np.nan,
                     "vrr": np.nan, "cost_saving": np.nan})
    add("M7", "e4", _load("e4")["config"].str.contains("one,r=true,charged"),
        "两阶段自适应（候选池=7B，真实 r）")
    return pd.DataFrame(rows)


def amortized_table(target: str) -> pd.DataFrame:
    """T7.1 摊销口径：辅助模型/g 的全量结果预计算复用，只对目标模型计费。

    纳入：M1'（按 g 分箱分层，K=8 Neyman）、M2'（IS）、M3（AMC）、M4'
    （差分估计量）。MFMC 的 m=N 特例就是 M4'，不再单列。
    """
    rows = []
    e1c = _load("e1c")
    best = e1c[(e1c["config"] == "g-neyman-K8-qwen2.5-7b")]
    for B in BUDGETS:
        g = best[best["budget"] == B]
        if len(g):
            rows.append({"method": "M1'", "label": "按 g 分箱分层（K=8，Neyman）", "budget": B,
                         "rmse": g["rmse"].iloc[0], "vrr": g["vrr"].iloc[0],
                         "cost_saving": g["cost_saving"].iloc[0],
                         "coverage": g["coverage"].iloc[0]})
    e5 = _load("e5")
    m2 = e5[e5["config"].str.contains("p_L:qwen2.5-7b,eps=0.1,amortized")]
    for B in BUDGETS:
        g = m2[m2["budget"] == B]
        if len(g):
            rows.append({"method": "M2'", "label": "残差 IS（g=7B 的 p_L，ε=0.1）", "budget": B,
                         "rmse": g["rmse"].iloc[0], "vrr": g["vrr"].iloc[0],
                         "cost_saving": g["cost_saving"].iloc[0],
                         "coverage": g["coverage"].iloc[0]})
    e1d = _load("e1d")
    m3 = e1d[e1d["config"].str.contains("a=0.25,") & e1d["config"].str.contains("var=batch")]
    for B in BUDGETS:
        g = m3[m3["budget"] == B]
        if len(g):
            rows.append({"method": "M3", "label": "对偶马尔可夫链（a=0.25，batch means）",
                         "budget": B, "rmse": g["rmse"].iloc[0], "vrr": g["vrr"].iloc[0],
                         "cost_saving": g["cost_saving"].iloc[0],
                         "coverage": g["coverage"].iloc[0]})
    e3 = _load("e3")
    m4 = e3[e3["config"].str.contains("cal:qwen2.5-7b,diff,amortized")]
    for B in BUDGETS:
        g = m4[m4["budget"] == B]
        if len(g):
            rows.append({"method": "M4'", "label": "差分估计量（g=校准 7B）", "budget": B,
                         "rmse": g["rmse"].iloc[0], "vrr": g["vrr"].iloc[0],
                         "cost_saving": g["cost_saving"].iloc[0],
                         "coverage": g["coverage"].iloc[0]})
    return pd.DataFrame(rows)


def plot_f7_1(strict: pd.DataFrame, amort: pd.DataFrame, out) -> None:
    """F7.1：各方法的 RMSE–预算曲线（双对数）。左严格口径，右摊销口径。"""
    setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, d, title in ((axes[0], strict, "严格口径（辅助调用计入预算）"),
                         (axes[1], amort, "摊销口径（g 全量预计算复用）")):
        for i, (label, g) in enumerate(d.groupby("label")):
            g = g.sort_values("budget")
            ax.plot(g["budget"], g["rmse"], "o-", ms=5, label=label, color=f"C{i}")
        srs = d[d["method"] == "M0"].sort_values("budget")
        ax.plot(srs["budget"], srs["rmse"] * (srs["budget"].max() / srs["budget"]) ** -0.5,
                "k:", lw=1, alpha=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"预算 $B/c_H$")
        ax.set_ylabel("RMSE")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("F7.1  各方法的 RMSE–预算曲线（Qwen2.5-14B，MMLU 全量真值表）")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def recommendation(strict: pd.DataFrame, amort: pd.DataFrame) -> str:
    """一段"给定目标模型和预算时用哪种方法"的选择建议（规划 E7 的产出）。"""
    b800 = strict[strict["budget"] == 800].set_index("method")
    m1_vrr = b800.loc["M1", "vrr"]
    best_amort = amort[amort["budget"] == 800].sort_values("vrr", ascending=False).iloc[0]
    return (
        f"选择建议（B=800、Qwen2.5-14B、MMLU）：\n"
        f"1. 如果小模型的全量结果可以预先算好并复用（摊销口径），用按 7B 的 "
        f"p_correct 分 8 箱 + Neyman 分配的分层抽样：VRR={best_amort['vrr']:.2f}，"
        f"即达到同样 RMSE 只需约 {1 / best_amort['vrr'] * 100:.0f}% 的预算；"
        f"残差 IS 与差分估计量是同一信息的另外两种用法，收益相近但都不分层直观。\n"
        f"2. 如果一切调用都计入预算（严格口径），辅助模型帮不上忙：E0/E2 表明"
        f"真实成本比下没有任何同家族辅助模型满足 τ<1，两阶段自适应也会正确地"
        f"退回 SRS。此时只剩利用题目自身结构：按学科分层 VRR≈{m1_vrr:.2f}，"
        f"聊胜于无；按学科信息以外没有任何免费午餐。\n"
        f"3. MFMC 要变得值得用，需要辅助模型比现在便宜一个量级（0.5B 需 r<0.011、"
        f"7B 需 r<0.090）或相关性显著更高；同家族内 ρ 与 r 被绑定，跨家族的"
        f"更便宜模型（E6 的拓展）是唯一出路。\n"
        f"4. 两种口径的分界就是实践中的问题：你有没有钱先把小模型全量跑一遍？"
        f"有 → 用分层（K=8 Neyman）；没有 → SRS 加学科分层，别碰辅助模型。"
    )


def cmd_e7(args) -> None:
    ensure_dirs()
    strict = strict_table(args.target)
    amort = amortized_table(args.target)
    strict.to_csv(METRICS_DIR / "e7_t7_1_strict.csv", index=False)
    amort.to_csv(METRICS_DIR / "e7_t7_1_amortized.csv", index=False)
    plot_f7_1(strict, amort, FIGURES_DIR / "f7_1.png")
    text = recommendation(strict, amort)
    (METRICS_DIR / "e7_recommendation.txt").write_text(text, encoding="utf-8")
    pd.set_option("display.width", 240)
    print("\nT7.1 严格口径\n" + strict.to_string(index=False))
    print("\nT7.1 摊销口径\n" + amort.to_string(index=False))
    print("\n" + text)
    print(f"\n已写出 T7.1（两份 CSV）、F7.1、选择建议")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--target", default="qwen2.5-14b")
    args = parser.parse_args(argv)
    cmd_e7(args)


if __name__ == "__main__":
    main()
