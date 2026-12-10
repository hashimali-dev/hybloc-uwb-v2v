"""Analysis of test set E according to prereg_E.md."""
import os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from paths import CACHE as _C, RESULTS as _R
CACHE = str(_C); OUT = str(_R)
D = pd.DataFrame(json.load(open(os.path.join(CACHE, 'E_rows.json'))))
D.to_csv(f'{OUT}/testE_per_run.csv', index=False)
rng = np.random.default_rng(13)


def boot_mean(x, n=2000):
    x = np.asarray(x); return np.percentile([rng.choice(x, x.size).mean() for _ in range(n)], [2.5, 97.5])


def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, ps[k] * (len(ps) - i))); adj[k] = run
    return adj


def p95(c, m):
    return D[(D.cond == c) & (D.method == m)].sort_values('run').p95.values


# summary
S = []
for (c, m), g in D.groupby(['cond', 'method']):
    lo, hi = boot_mean(g.p95)
    S.append(dict(cond=c, method=m, p95_mean=g.p95.mean(), p95_lo=lo, p95_hi=hi, p95_median=g.p95.median(),
                  anees_median=g.anees.median(), gt1m=int((g['max'] > 1).sum()), gt5m=int((g['max'] > 5).sum()),
                  failed=int(g.failed.sum())))
S = pd.DataFrame(S); S.to_csv(f'{OUT}/testE_summary.csv', index=False)


def family(name, tests):
    rows = []
    for c, a, b in tests:
        x, y = p95(c, a), p95(c, b); d = x - y; lo, hi = boot_mean(d)
        rows.append(dict(family=name, cond=c, a=a, b=b, mean_a=x.mean(), mean_b=y.mean(), diff=d.mean(), diff_lo=lo, diff_hi=hi,
                         a_better_runs=int((d < 0).sum()), n=len(d), p=wilcoxon(x, y).pvalue))
    adj = holm([r['p'] for r in rows])
    for r, q in zip(rows, adj): r['p_holm'] = q
    return rows


E13_nh = [c for c in S.cond.unique() if c[:2] in ('E1', 'E3') and ('nominal' in c or 'heavy' in c)]
EGO = [c for c in S.cond.unique() if 'egoout' in c]
T = []
T += family('H1: MCC-HybLoc vs HybLoc (nominal, heavy; measured errors)', [(c, 'MCC-HybLoc', 'HybLoc') for c in sorted(E13_nh)])
T += family('H2: MCC-HybLoc vs MCC-UKF (ego outage)', [(c, 'MCC-HybLoc', 'MCC-UKF') for c in sorted(EGO)])
T += family('S1: MCC-HybLoc vs MCC-UKF (nominal, heavy)', [(c, 'MCC-HybLoc', 'MCC-UKF') for c in sorted(E13_nh) + ['E2_heavy', 'E2_nominal']])
T += family('S2: MCC-HybLoc vs HybLoc (ego outage)', [(c, 'MCC-HybLoc', 'HybLoc') for c in sorted(EGO)])
T += family('desc: Huber-UKF vs MCC-UKF', [(c, 'Huber-UKF', 'MCC-UKF') for c in sorted(S.cond.unique())])
T += family('desc: Huber-UKF vs UKF+G', [(c, 'Huber-UKF', 'UKF+G') for c in sorted(S.cond.unique())])
T += family('desc: MCC-HybLoc vs HybLoc (E2)', [(c, 'MCC-HybLoc', 'HybLoc') for c in ['E2_nominal', 'E2_heavy', 'E2_fullout']])
T = pd.DataFrame(T); T.to_csv(f'{OUT}/testE_tests.csv', index=False)
pd.set_option('display.width', 250)
for v in ['p95_mean', 'p95_median', 'anees_median', 'gt1m', 'gt5m']:
    print(v); print(S.pivot(index='method', columns='cond', values=v).round(3).to_string())
print(T[['family', 'cond', 'mean_a', 'mean_b', 'diff', 'diff_lo', 'diff_hi', 'a_better_runs', 'p', 'p_holm']].round(4).to_string())
