"""Protocol G3 analysis: network PCRLB vs ego RMSE (epochs 10-1200, 30 runs per scenario)."""
import os, json, numpy as np, pandas as pd
from paths import CACHE as _C, RESULTS as _R
CACHE = str(_C); OUT = str(_R)
rows = json.load(open(f'{CACHE}/G3_rows.json')); out = []
for s in sorted({r['scenario'] for r in rows}):
    rr = [r for r in rows if r['scenario'] == s]
    res = dict(scenario=s, runs=len(rr))
    for b in ['bound_los', 'bound_all', 'bound_nov2v']:
        res[b] = float(np.sqrt(np.mean([np.mean(r[b][10:]) for r in rr])))
    for m in ['none', 'naive', 'hybloc', 'central']:
        res[m] = float(np.sqrt(np.mean([np.mean(np.square(r[m][10:])) for r in rr])))
        res[m + '_ratio_los'] = res[m] / res['bound_los']
    out.append(res)
T = pd.DataFrame(out); T.to_csv(f'{OUT}/testG3_network_bound.csv', index=False); print(T.round(4).T.to_string())
