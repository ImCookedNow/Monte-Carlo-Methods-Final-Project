"""S6  Ideal Neyman allocation (K=8) for every helper size, run with the team's own E1c code.

The team's E1c covers the 7B only. The 7B is run again here as a check against e1c_metrics.csv.
Usage: python scripts/presentation_neyman_helpers.py qwen2.5-3b   (one helper per process)
"""
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.mfmc import simulate  # noqa: E402
from src.mfmc.population import load_population  # noqa: E402

TARGET, K = "qwen2.5-14b", 8
helper = sys.argv[1]
pop = load_population(ROOT / "data" / "truth_table.parquet")
y, N = pop.y(TARGET), pop.N
s2 = y.var(ddof=1)
raw = simulate.run_stratified(pop, TARGET, by="g", alloc="neyman", g_model=helper, K=K)
# same VRR convention as the team's summary: simulated SRS variance over simulated design variance
srs = pd.read_csv(ROOT / "results" / "metrics" / "e1a_metrics.csv").query("method == 'srs'").set_index("budget")["var_emp"]
rows = []
for budget, d in raw.groupby("budget"):
    est = d["theta_hat"]
    var = est.var(ddof=1)
    rows.append(dict(helper=helper, target=TARGET, budget=int(budget), bias=est.mean() - y.mean(),
                     rmse=math.sqrt(((est - y.mean()) ** 2).mean()), vrr=srs[budget] / var,
                     n_eq=1 / (var / s2 + 1 / N)))
pd.DataFrame(rows).to_csv(ROOT / "results" / "metrics" / f"supp_s6_ideal_neyman_{helper}.csv", index=False)
