"""Analysis for protocol prereg_G.md (design selection and test hypotheses)."""
import os, sys, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest, beta
from paths import CACHE as _C, RESULTS as _R
CACHE = str(_C); OUT = str(_R)
pd.set_option('display.width', 250)


def summary(D):
    S = []
    for (c, m), g in D.groupby(['cond', 'method']):
        S.append(dict(cond=c, method=m, p95_mean=g.p95.mean(), p95_median=g.p95.median(), anees_median=g.anees.median(),
                      gt1m=int((g['max'] > 1).sum()), gt5m=int((g['max'] > 5).sum()), failed=int(g.failed.sum()),
                      fallback_runs=int((g.fallbacks > 0).sum()), fallbacks=int(g.fallbacks.sum())))
    return pd.DataFrame(S)


if sys.argv[1] == 'design':
    D = pd.DataFrame(json.load(open(f'{CACHE}/G1_rows.json'))); D.to_csv(f'{OUT}/testG1_design_per_run.csv', index=False)
    S = summary(D); S.to_csv(f'{OUT}/testG1_design_summary.csv', index=False)
    print(S.round(4).to_string())
    syn = S[S.cond.str.startswith('syn')].groupby('method')[['gt5m', 'gt1m']].sum()
    meas = S[S.cond.str.startswith('meas')].groupby('method').p95_mean.mean()
    T = syn.join(meas.rename('meas_mean')); ref = T.loc['MCC-UKF', 'meas_mean']
    T['eligible'] = T.meas_mean <= ref + 0.005
    cands = T.loc[['MCC-S', 'MCC-F', 'MCC-SF']]
    pool = cands[cands.eligible] if cands.eligible.any() else cands
    sel = pool.sort_values(['gt5m', 'gt1m', 'meas_mean']).index[0]
    print(T); print('eligible any:', bool(cands.eligible.any()), 'selected:', sel,
          'fewer >5 m than MCC-UKF:', bool(T.loc[sel, 'gt5m'] < T.loc['MCC-UKF', 'gt5m']))
    json.dump(dict(selected=sel, table=T.reset_index().to_dict('records')), open(f'{OUT}/testG1_selection.json', 'w'), indent=1)
else:
    X = sys.argv[2]; XH = f'MCC-{X}-HybLoc'
    D = pd.DataFrame(json.load(open(f'{CACHE}/G2_rows.json'))); D.to_csv(f'{OUT}/testG2_per_run.csv', index=False)
    S = summary(D); S.to_csv(f'{OUT}/testG2_summary.csv', index=False)
    for v in ['p95_mean', 'p95_median', 'gt1m', 'gt5m', 'anees_median', 'fallback_runs']:
        print(v); print(S.pivot(index='method', columns='cond', values=v).round(3).to_string())
    P = lambda c, m: D[(D.cond == c) & (D.method == m)].sort_values('run')
    syn = [c for c in D.cond.unique() if c.startswith('syn')]
    a = np.concatenate([(P(c, XH)['max'] > 5).values for c in syn]); b = np.concatenate([(P(c, 'MCC-HybLoc')['max'] > 5).values for c in syn])
    n10, n01 = int((~a & b).sum()), int((a & ~b).sum())
    pm = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 > 0 else 1.0
    k = int(a.sum()); ub = beta.ppf(0.975, k + 1, a.size - k) if k < a.size else 1.0
    res = dict(H1=dict(failures_X=k, failures_MCCHybLoc=int(b.sum()), discordant_X_better=n10, discordant_X_worse=n01,
                       mcnemar_p=pm, X_failure_rate_upper95=ub, n=int(a.size)))
    rng = np.random.default_rng(19); h2 = []
    mn = [c for c in D.cond.unique() if c.startswith('meas') and ('nominal' in c or 'heavy' in c)]
    for c in sorted(mn):
        d = P(c, XH).p95.values - P(c, 'MCC-HybLoc').p95.values
        bs = [rng.choice(d, d.size).mean() for _ in range(2000)]
        h2.append(dict(cond=c, diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), pass_=np.percentile(bs, 97.5) < 0.005))
    res['H2'] = dict(all_pass=bool(all(r['pass_'] for r in h2)), rows=h2)
    h3 = []
    for c in sorted(mn):
        x, y = P(c, XH).p95.values, P(c, 'HybLoc').p95.values
        h3.append(dict(cond=c, mean_X=x.mean(), mean_HybLoc=y.mean(), p=wilcoxon(x, y).pvalue, X_better_runs=int((x < y).sum())))
    ps = np.array([r['p'] for r in h3]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, kk in enumerate(o):
        run = max(run, min(1, ps[kk] * (len(ps) - i))); adj[kk] = run
    for r, q in zip(h3, adj): r['p_holm'] = q
    res['H3'] = h3
    res['X_HybLoc_runs_above_5m_all_conditions'] = int((D[D.method == XH]['max'] > 5).sum())
    json.dump(res, open(f'{OUT}/testG2_hypotheses.json', 'w'), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
