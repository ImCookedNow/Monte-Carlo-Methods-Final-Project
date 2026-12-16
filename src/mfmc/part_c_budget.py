"""Part C: budget accounting (strict vs amortized) for E5 and E1d.

Costs are in units of one target-model (14B) call, c_H = 1.
Cheap-model cost ratios come from configs/models.yaml (n_params_L / n_params_H).

- strict:    charge the full-bank cheap predictions the method needs (N * sum of
             cheap cost ratios) plus any pilot cost, then spend the rest on
             target calls.
- amortized: cheap predictions are treated as already available; only target
             calls (and an explicitly passed pilot cost) are charged.

Infeasible settings are returned with a reason, never silently dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import config

MODELS_FILE = config.ROOT / "configs" / "models.yaml"
TARGET_MODEL = "qwen2.5-14b"
ACCOUNTING_MODES = ("strict", "amortized")


def load_cost_ratios(target: str = TARGET_MODEL, path: Path = MODELS_FILE) -> dict[str, float]:
    """Return {model: n_params(model) / n_params(target)} from models.yaml."""
    with open(path, encoding="utf-8") as f:
        models = yaml.safe_load(f)["models"]
    if target not in models:
        raise KeyError(f"target model {target!r} not in {path}")
    c_h = float(models[target]["n_params"])
    return {name: float(m["n_params"]) / c_h for name, m in models.items()}


@dataclass(frozen=True)
class BudgetPlan:
    budget: float
    accounting: str
    n: int  # number of target calls (with-replacement draws)
    aux_cost: float  # cost charged for cheap predictions
    pilot_cost: float
    actual_cost: float  # aux_cost + pilot_cost + n * c_h, always <= budget when feasible
    feasible: bool
    variance_supported: bool  # needs n >= 2
    reason: str


def plan_budget(
    budget: float,
    n_bank: int,
    accounting: str,
    aux_cost_ratios: list[float] | tuple[float, ...] = (),
    c_h: float = 1.0,
    pilot_cost: float = 0.0,
) -> BudgetPlan:
    """Turn a total budget into a number of target calls n.

    aux_cost_ratios: cost ratio c_L / c_H of every cheap model the predictor
    needs on the full bank (an ensemble lists each model).
    """
    if accounting not in ACCOUNTING_MODES:
        raise ValueError(f"accounting must be one of {ACCOUNTING_MODES}, got {accounting!r}")
    if n_bank <= 0:
        raise ValueError("n_bank must be positive")
    if c_h <= 0 or budget < 0 or pilot_cost < 0 or any(r < 0 for r in aux_cost_ratios):
        raise ValueError("costs and budget must be non-negative (c_h > 0)")

    aux_cost = n_bank * c_h * float(sum(aux_cost_ratios)) if accounting == "strict" else 0.0
    remaining = budget - aux_cost - pilot_cost
    n = math.floor(remaining / c_h + 1e-9) if remaining > 0 else 0
    actual = aux_cost + pilot_cost + n * c_h

    if n <= 0:
        reason = (
            f"infeasible: cheap predictions cost {aux_cost:.1f} + pilot {pilot_cost:.1f} "
            f"leaves {remaining:.1f} < one target call"
        )
        return BudgetPlan(budget, accounting, 0, aux_cost, pilot_cost, aux_cost + pilot_cost, False, False, reason)
    reason = "ok" if n >= 2 else "n=1: variance estimate unsupported"
    return BudgetPlan(budget, accounting, n, aux_cost, pilot_cost, actual, True, n >= 2, reason)
