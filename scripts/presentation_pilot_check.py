"""S5: how often the two-stage pilot (E4) falls back to random sampling, and predicted against observed variance.

    python -m scripts.presentation_pilot_check      (from the repository root; 2,000 repeats per setting)
"""
import pandas as pd
from src.mfmc.pilot import BUDGETS, build_pool, run_two_stage
from src.mfmc.population import load_population
pop=load_population(); T='qwen2.5-14b'; out=[]
for tag,ro in (('ours',None),('0.05',.05),('0.01',.01)):
  for pool in ('one','binary','cont'):
    cand=build_pool(pop,T,pool)
    if ro is not None: cand=[(a,b,ro) for a,b,_ in cand]
    for npi in (30,50,100,200,400):
      Bs=BUDGETS if tag=='0.05' else (800,)
      d=run_two_stage(pop,T,cand,npi,budgets=Bs,R=2000,seed=99,charge_pilot=True)
      for B,g in d.groupby('budget'):
        out.append(dict(r=tag,pool=pool,npilot=npi,budget=B,fallback=g.fallback.mean(),n_mean=g.n.mean(),m_mean=g.m.mean(),
          pred=g.var_theory.astype(float).mean(),actual=g[g.fallback==0].theta_hat.var() if (g.fallback==0).sum()>100 else float('nan'),used=(g.fallback==0).sum(),
          top=g.choice.value_counts(normalize=True).round(3).to_dict()))
d=pd.DataFrame(out); d.to_csv('results/metrics/supp_s5_pilot_diagnostics.csv',index=False)
print(d[d.budget==800].to_string())
