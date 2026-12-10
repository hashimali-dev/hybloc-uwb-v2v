from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
W = str(WORK)
D = pd.DataFrame(json.load(open(f'{W}/.cache/stress_rows.json')))
out = str(RESULTS)
D.to_csv(f'{out}/stress_per_run.csv', index=False)
rows = []
for (v, m), g in D.groupby(['variant', 'method']):
    rng = np.random.default_rng(1); x = g.p95.values
    bs = [rng.choice(x, x.size).mean() for _ in range(2000)]
    rows.append(dict(variant=v, method=m, p95_mean=x.mean(), p95_lo=np.percentile(bs, 2.5), p95_hi=np.percentile(bs, 97.5),
                     p95_median=np.median(x), anees_median=g.anees.median(), gt1m=int((g['max'] > 1).sum()), gt5m=int((g['max'] > 5).sum()),
                     failed=int(g.failed.sum()), corr_los=g.corr_los.mean(), t_ms=g.t_epoch_ms.mean()))
S = pd.DataFrame(rows)
# paired Wilcoxon HybLoc vs each, Holm within variant
for v in S.variant.unique():
    h = D[(D.variant == v) & (D.method == 'HybLoc')].sort_values('run').p95.values
    others = [m for m in S.method.unique() if m != 'HybLoc']
    ps = []
    for m in others:
        o = D[(D.variant == v) & (D.method == m)].sort_values('run').p95.values
        ps.append(1.0 if np.allclose(h, o) else wilcoxon(h, o).pvalue)
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(order):
        run = max(run, min(1, ps[k] * (len(ps) - i))); adj[k] = run
    for m, p in zip(others, adj):
        S.loc[(S.variant == v) & (S.method == m), 'p_holm_vs_HybLoc'] = p
S.to_csv(f'{out}/stress_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S.pivot(index='method', columns='variant', values='p95_mean').round(3))
print(S.pivot(index='method', columns='variant', values='p95_median').round(3))
print(S.pivot(index='method', columns='variant', values='anees_median').round(2))
print(S.pivot(index='method', columns='variant', values='gt1m'))
print(S.pivot(index='method', columns='variant', values='gt5m'))
print(S.pivot(index='method', columns='variant', values='p_holm_vs_HybLoc').round(4))
print(S.groupby('variant').corr_los.first().round(3), 'failed', S.failed.sum())
