"""Summaries of the pre-registered additions: test set D, centralized filter, PCRLB."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
W = str(WORK); OUT = str(RESULTS)
rows = json.load(open(f'{W}/.cache/ext_rows.json'))
rng = np.random.default_rng(7)


def boot(x, n=2000):
    x = np.asarray(x); b = [rng.choice(x, x.size).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(order):
        run = max(run, min(1, ps[k] * (len(ps) - i))); adj[k] = run
    return adj


# ---- test set D
D = pd.DataFrame([r for r in rows if r['kind'] == 'D'])
D.to_csv(f'{OUT}/testD_per_run.csv', index=False)
S = []
for c, g in D.groupby('cond'):
    h = g[g.method == 'HybLoc'].sort_values('run').p95.values
    others = [m for m in g.method.unique() if m != 'HybLoc']; ps = []
    for m in others:
        o = g[g.method == m].sort_values('run').p95.values
        ps.append(1.0 if np.allclose(h, o) else wilcoxon(h, o).pvalue)
    adj = dict(zip(others, holm(np.array(ps))))
    for m, gm in g.groupby('method'):
        lo, hi = boot(gm.p95)
        S.append(dict(cond=c, method=m, p95_mean=gm.p95.mean(), p95_lo=lo, p95_hi=hi, p95_median=gm.p95.median(),
                      anees_median=gm.anees.median(), gt1m=int((gm['max'] > 1).sum()), gt5m=int((gm['max'] > 5).sum()),
                      failed=int(gm.failed.sum()), p_holm_vs_HybLoc=adj.get(m, np.nan)))
S = pd.DataFrame(S); S.to_csv(f'{OUT}/testD_summary.csv', index=False)
pd.set_option('display.width', 250)
print(S.pivot(index='method', columns='cond', values='p95_mean').round(3))
print(S.pivot(index='method', columns='cond', values='p95_median').round(3))
print(S.pivot(index='method', columns='cond', values='anees_median').round(2))
print(S.pivot(index='method', columns='cond', values='gt1m'))
print(S.pivot(index='method', columns='cond', values='p_holm_vs_HybLoc').round(4))

# ---- centralized
C = pd.DataFrame([r for r in rows if r['kind'] == 'CEN']).drop(columns='kind')
N = pd.read_csv(f'{OUT}/network_per_run.csv')
A = pd.concat([N[[c for c in C.columns if c in N.columns]], C], ignore_index=True)
A.to_csv(f'{OUT}/network_with_central_per_run.csv', index=False)
T = []
for (s, m), g in A.groupby(['scenario', 'mode']):
    e = g[g.vehicle == 0]
    T.append(dict(scenario=s, mode=m, ego_p95=e.p95.mean(), ego_p95_median=e.p95.median(), ego_anees=e.anees.median(),
                  all_anees=g.anees.median(), gt1m=int((g['max'] > 1).sum()), gt5m=int((g['max'] > 5).sum())))
T = pd.DataFrame(T)
for s in A.scenario.unique():
    a = A[(A.scenario == s) & (A.vehicle == 0) & (A['mode'] == 'hybloc')].sort_values('run').p95.values
    b = A[(A.scenario == s) & (A.vehicle == 0) & (A['mode'] == 'central')].sort_values('run').p95.values
    d = a - b; lo, hi = boot(d)
    T.loc[(T.scenario == s) & (T['mode'] == 'central'), ['diff_hyb_minus_cen', 'diff_lo', 'diff_hi', 'p_wilcoxon']] = \
        [d.mean(), lo, hi, wilcoxon(a, b).pvalue]
T.to_csv(f'{OUT}/network_with_central_summary.csv', index=False)
print(T.round(4).to_string())

# ---- PCRLB
R = [r for r in rows if r['kind'] == 'CR']
out = []; curves = {}
for cond in ('nolos', 'nominal_oracle'):
    rr = sorted([r for r in R if r['cond'] == cond], key=lambda r: r['run'])
    Bd = np.array([r['bound'] for r in rr])
    bound_k = np.sqrt((Bd ** 2).mean(0)); curves[(cond, 'bound')] = bound_k
    res = dict(cond=cond, bound=bound_k[10:].mean())
    for m in ("EKF", "UKF", "UKF+G", "MCC-UKF"):
        E = np.array([r[m] for r in rr]); rm = np.sqrt((E ** 2).mean(0)); curves[(cond, m)] = rm
        bs = []
        for _ in range(1000):
            i = rng.integers(len(rr), size=len(rr)); bs.append(np.sqrt((E[i] ** 2).mean(0))[10:].mean())
        res[m] = rm[10:].mean(); res[m + '_lo'], res[m + '_hi'] = np.percentile(bs, [2.5, 97.5])
        res[m + '_ratio'] = res[m] / res['bound']
    out.append(res)
P = pd.DataFrame(out); P.to_csv(f'{OUT}/pcrlb_summary.csv', index=False)
np.savez(f'{OUT}/pcrlb_curves.npz', **{f'{a}|{b}': v for (a, b), v in curves.items()})
print(P.round(4).T)
