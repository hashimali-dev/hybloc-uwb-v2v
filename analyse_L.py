"""Protocol L, part L2 analysis (prereg_L.md). Usage: python analyse_L.py <L_rows.json> <out_dir>"""
import sys, os, json, numpy as np, pandas as pd

rows, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
D = pd.DataFrame(json.load(open(rows)))
D['gt1'] = D['max'] > 1.0
D['gt5'] = D['max'] > 5.0
summ = D.groupby(['cond', 'method']).agg(runs=('p95', 'size'), p95_mean=('p95', 'mean'), p95_median=('p95', 'median'),
                                         anees_median=('anees', 'median'), gt1m=('gt1', 'sum'), gt5m=('gt5', 'sum'),
                                         failed=('failed', 'sum')).reset_index()
summ.to_csv(f'{OUT}/testL_summary.csv', index=False)


def W(c, m):
    return D[(D.cond == c) & (D.method == m)].set_index('run')


def boot_ratio(a, b, seed, B=2000):
    r = np.random.default_rng(seed); n = len(a); idx = r.integers(0, n, (B, n))
    v = a[idx].mean(1) / b[idx].mean(1)
    return float(a.mean() / b.mean()), [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def boot_diff(a, b, seed, B=2000):
    r = np.random.default_rng(seed); n = len(a); idx = r.integers(0, n, (B, n))
    v = (a - b)[idx].mean(1)
    return float((a - b).mean()), [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


H = {}
a, b = W('ego_block', 'HybLoc').p95, W('ego_block', 'UKF+G').p95
r, ci = boot_ratio(a.values, b.loc[a.index].values, 29)
H['HL1'] = dict(ratio_HybLoc_over_UKFG=r, ci95=ci, met=ci[1] < 0.5)
a, b = W('nom_block', 'HybLoc').p95, W('nom_block', 'UKF+G').p95
d, ci = boot_diff(a.values, b.loc[a.index].values, 29)
H['HL3'] = dict(mean_diff_m=d, ci95=ci, met=ci[1] < 0.005)
H['HL2'] = dict(anees_median_real=float(W('ego_block', 'HybLoc').anees.median()),
                anees_median_gauss=float(W('ego_gauss', 'HybLoc').anees.median()))
deg = {}
for real, gauss in (('ego_block', 'ego_gauss'), ('nom_block', 'nom_gauss'), ('ego_iid', None), ('X_ego_allepoch', 'ego_gauss'),
                    ('ego_p105', 'ego_gauss'), ('ego_p104', 'ego_gauss'), ('ego_allrange', 'ego_gauss')):
    if gauss is None or real not in set(D.cond):
        continue
    for m in ('HybLoc', 'MCC-HybLoc'):
        a = W(real, m).p95; b = W(gauss, m).p95.loc[a.index]
        r, ci = boot_ratio(a.values, b.values, 29)
        read = 'little degradation' if ci[1] <= 1.25 else ('substantial degradation' if ci[0] >= 1.5 else 'moderate degradation')
        deg[f'{real}/{m}'] = dict(ratio_real_over_gauss=r, ci95=ci, reading=read, runs=int(len(a)))
H['degradation'] = deg
json.dump(H, open(f'{OUT}/testL_hypotheses.json', 'w'), indent=1)
pd.set_option('display.width', 200)
print(summ.round(3).to_string(index=False))
print(json.dumps(H, indent=1))
