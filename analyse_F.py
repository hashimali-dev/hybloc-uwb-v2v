"""Analysis for protocol prereg_F.md."""
import os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from paths import CACHE as _C, RESULTS as _R
CACHE = str(_C); OUT = str(_R)
D = pd.DataFrame(json.load(open(os.path.join(CACHE, 'F_rows.json'))))
D.to_csv(f'{OUT}/testF_per_run.csv', index=False)
E = pd.read_csv(f'{OUT}/testE_per_run.csv') if os.path.exists(f'{OUT}/testE_per_run.csv') else pd.read_csv(str(_R.parent / 'results_published' / 'testE_per_run.csv'))
rng = np.random.default_rng(17)
boot = lambda x: np.percentile([rng.choice(x, len(x)).mean() for _ in range(2000)], [2.5, 97.5])
S = []
for (k, c, m), g in D.groupby(['kind', 'cond', 'method']):
    S.append(dict(kind=k, cond=c, method=m, p95_mean=g.p95.mean(), p95_median=g.p95.median(), anees_median=g.anees.median(),
                  gt1m=int((g['max'] > 1).sum()), gt5m=int((g['max'] > 5).sum())))
S = pd.DataFrame(S); S.to_csv(f'{OUT}/testF_summary.csv', index=False)
# F1 paired comparison with test set E (UKF+G neighbours)
F1 = []
for c in D[D.kind == 'F1'].cond.unique():
    for m in ['HybLoc', 'MCC-HybLoc']:
        a = D[(D.kind == 'F1') & (D.cond == c) & (D.method == m)].sort_values('run')
        b = E[(E.cond == c) & (E.method == m)].sort_values('run')
        d = a.p95.values - b.p95.values; lo, hi = boot(d)
        F1.append(dict(cond=c, method=m, mcc_nb_mean=a.p95.mean(), ukfg_nb_mean=b.p95.mean(), diff=d.mean(), lo=lo, hi=hi,
                       p=wilcoxon(a.p95.values, b.p95.values).pvalue if np.any(d != 0) else 1.0,
                       gt1m_mcc_nb=int((a['max'] > 1).sum()), gt5m_mcc_nb=int((a['max'] > 5).sum()), anees_mcc_nb=a.anees.median()))
F1 = pd.DataFrame(F1)
m = F1.method == 'MCC-HybLoc'; ps = F1.loc[m, 'p'].values; o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
for i, k in enumerate(o):
    run = max(run, min(1, ps[k] * (len(ps) - i))); adj[k] = run
F1.loc[m, 'p_holm'] = adj
F1.to_csv(f'{OUT}/testF1_paired.csv', index=False)
pd.set_option('display.width', 250)
print(F1.round(4).to_string())
F2 = S[S.kind == 'F2'].copy()
F2['b'] = F2.cond.str.extract(r'b([0-9.]+)_')[0].astype(float); F2['p'] = F2.cond.str.extract(r'_p([0-9.]+)')[0].astype(float)
for v in ['p95_mean', 'p95_median', 'gt5m', 'anees_median']:
    print(v); print(F2.pivot_table(index=['p', 'b'], columns='method', values=v).round(3).to_string())
F2.to_csv(f'{OUT}/testF2_sweep.csv', index=False)
