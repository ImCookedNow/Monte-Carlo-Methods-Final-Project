"""计划内图表（规划 6.7）。records 由各实验 CLI 先生成，这里只负责画。

    python -m src.mfmc.plots f1_1            # E1a 的 F1.1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES_DIR, METRICS_DIR, ensure_dirs, setup_matplotlib


def plot_f1_1(records: pd.DataFrame, out: Path) -> Path:
    """F1.1：SRS 的经验方差对解析方差（规划 E1a）。

    每档预算画两个点：R 次估计的经验方差、解析方差 S_H²(1/n−1/N)，
    并标注两者的比值（规划 6.5 的理论—模拟一致性指标）。
    """
    setup_matplotlib()
    var_emp = records.groupby("budget")["theta_hat"].var(ddof=1).sort_index()
    var_theory = records.groupby("budget")["var_theory"].first().sort_index()
    R = int(records.groupby("budget").size().iloc[0])

    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    ax.plot(var_emp.index, var_emp.values, "o-", label="经验方差")
    ax.plot(var_theory.index, var_theory.values, "--", label=r"解析方差 $S_H^2(1/n-1/N)$")
    for budget, v in var_emp.items():
        ratio = v / var_theory[budget]
        ax.annotate(f"{ratio:.2f}", (budget, v), textcoords="offset points",
                    xytext=(0, 8), fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"预算 $B/c_H$（$c_H=1$，即 $n$）")
    ax.set_ylabel(r"$\operatorname{Var}(\hat\theta)$")
    ax.set_title(f"F1.1  SRS 的经验方差对解析方差（R={R}）")
    ax.grid(alpha=0.3)
    ax.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def cmd_f1_1(args: argparse.Namespace) -> None:
    records = pd.read_parquet(args.records)
    out = Path(args.out) if args.out else FIGURES_DIR / "f1_1.png"
    ensure_dirs()
    print(f"已写出 {plot_f1_1(records, out)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    f11 = sub.add_parser("f1_1", help="SRS 的经验方差对解析方差（E1a，规划 F1.1）")
    f11.add_argument("--records", default=str(METRICS_DIR / "e1a_records.parquet"),
                     help="e1a 的 records parquet，由 simulate e1a 生成")
    f11.add_argument("--out", default=None, help="默认 results/figures/f1_1.png")
    f11.set_defaults(func=cmd_f1_1)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
