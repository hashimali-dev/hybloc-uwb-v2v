"""Statistics for the HybLoc v3 study: tables, paired tests, bootstrap CIs."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
CACHE = str(CACHE)
OUT = str(RESULTS)
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(CACHE + '/v3B_rows.json'))
df = pd.DataFrame(rows)
df['diverged'] = df['max'] > 5.0
df.to_csv(f'{OUT}/per_run_metrics.csv', index=False)
ORDER = ["DR", "LS", "EKF", "UKF", "MCC-UKF", "UKF+G", "CI-plain", "CI-accept", "HybLoc"]
rng = np.random.default_rng(0)


def boot(x, B=2000):
    x = np.asarray(x); i = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(x[i].mean(1), [2.5, 97.5])


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


core = df[df.group == 'core']
tab = []
for sc, g in core.groupby('scenario'):
    hy = g[g.method == 'HybLoc'].sort_values('run')
    others = [m for m in ORDER if m != 'HybLoc' and m in set(g.method)]
    pv = []
    for m in others:
        o = g[g.method == m].sort_values('run')
        d = o['p95'].values - hy['p95'].values
        pv.append(wilcoxon(o['p95'].values, hy['p95'].values).pvalue if np.any(d != 0) else 1.0)
    padj = dict(zip(others, holm(pv)))
    for m in ORDER:
        s = g[g.method == m]
        if s.empty:
            continue
        r = dict(scenario=sc, method=m, n=len(s))
        for k in ('rmse', 'median', 'p95'):
            lo, hi = boot(s[k]); r[k] = s[k].mean(); r[k + '_lo'] = lo; r[k + '_hi'] = hi
        r['anees'] = s['anees'].median() if s['anees'].notna().any() else np.nan
        r['diverged'] = int(s['diverged'].sum()); r['worst'] = s['max'].max()
        r['t_ms'] = s['t_epoch_ms'].mean()
        r['p_holm_vs_HybLoc'] = padj.get(m, np.nan)
        tab.append(r)
T = pd.DataFrame(tab)
T['method'] = pd.Categorical(T.method, ORDER); T = T.sort_values(['scenario', 'method'])
T.round(4).to_csv(f'{OUT}/core_summary.csv', index=False)
sw = df[df.group == 'sweep'].copy()
sw['factor'] = sw.scenario.str.split('|').str[0]
S = sw.groupby(['scenario', 'method']).agg(median=('median', 'mean'), p95=('p95', 'mean'),
                                          anees=('anees', 'median'), diverged=('diverged', 'sum'), n=('run', 'count')).reset_index()
S.round(4).to_csv(f'{OUT}/sweep_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
for sc in ['nominal', 'heavy_nlos', 'full_outage', 'ego_outage']:
    print(sc); print(T[T.scenario == sc][['method', 'median', 'p95', 'p95_lo', 'p95_hi', 'rmse', 'anees', 'diverged', 'worst', 't_ms', 'p_holm_vs_HybLoc']].round(4).to_string(index=False))
print(S.pivot(index='scenario', columns='method', values='p95').round(3))
print(S.pivot(index='scenario', columns='method', values='anees').round(2))
print(S.pivot(index='scenario', columns='method', values='diverged'))

# ---------------- full-network experiment
net = pd.DataFrame(json.load(open(CACHE + '/net_rows.json')))
net['diverged'] = net['max'] > 5.0
net.to_csv(f'{OUT}/network_per_run.csv', index=False)
NM = ['none', 'naive', 'ci', 'hybloc']
nrow = []
for (sc, mode), g in net.groupby(['scenario', 'mode']):
    ego = g[g.vehicle == 0]; allv = g.groupby('run')[['p95', 'anees']].mean()
    lo, hi = boot(ego['p95'])
    nrow.append(dict(scenario=sc, mode=mode, ego_p95=ego['p95'].mean(), ego_p95_lo=lo, ego_p95_hi=hi,
                     ego_anees=ego['anees'].median(), all_p95=allv['p95'].mean(), all_anees=allv['anees'].median(),
                     diverged_vehicle_runs=int(g['diverged'].sum()), worst=g['max'].max(), failed=int(g['failed'].sum())))
NT = pd.DataFrame(nrow); NT['mode'] = pd.Categorical(NT['mode'], NM); NT = NT.sort_values(['scenario', 'mode'])
# paired tests on ego p95: hybloc vs others
pt = []
for sc, g in net[net.vehicle == 0].groupby('scenario'):
    h = g[g['mode'] == 'hybloc'].sort_values('run')['p95'].values
    ps = []; ms = [m for m in NM if m != 'hybloc']
    for m in ms:
        o = g[g['mode'] == m].sort_values('run')['p95'].values
        ps.append(wilcoxon(o, h).pvalue if np.any(o != h) else 1.0)
    for m, pa in zip(ms, holm(ps)):
        pt.append(dict(scenario=sc, mode=m, p_holm_vs_hybloc=pa))
NT = NT.merge(pd.DataFrame(pt), on=['scenario', 'mode'], how='left')
NT.round(4).to_csv(f'{OUT}/network_summary.csv', index=False)
print(NT.round(3).to_string(index=False))
