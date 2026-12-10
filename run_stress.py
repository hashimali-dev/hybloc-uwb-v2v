"""Test set C (seeds 4,000,000+): stress tests and ablations requested in review.
All settings fixed before any run; results reported whatever they show."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import os, json, time, numpy as np, pickle
from multiprocessing import Pool
import hybloc_v3 as H
CFG = json.load(open(HERE / 'v3_config.json'))
BASE = dict(H.P0, **{k: v for k, v in CFG.items() if k in H.P0})
EGO = dict(outage=(50.0, 80.0), outage_ego_only=True)
VARIANTS = {
  'ego_base':     dict(EGO),
  'ego_anchorerr':dict(EGO, anchor_err=0.10),
  'ego_v2vnlos':  dict(EGO, v2v_nlos=0.15),
  'nom_smallbias':dict(p_nlos=0.30, nlos_mean=0.20),
  'ego_combined': dict(EGO, anchor_err=0.10, v2v_nlos=0.15, p_nlos=0.30),
}
METHODS = ["UKF+G", "UKF+G-noR", "MCC-UKF", "MCC-UKF+G", "CI-accept", "HybLoc", "HybLoc-noC", "HybLoc-2Hz"]
NRUN = 50
CK = os.path.join(str(CACHE), 'stress_ckpt'); os.makedirs(CK, exist_ok=True)

def corr_los(sim, e_ego):
    nbr = sim['nbr']; out = []
    if nbr['n'] == 0: return np.nan
    a = []; b = []
    xy = sim['ego']['xy']
    for j, d in enumerate(sim['nbs']):
        u = xy - d['xy']; r = np.linalg.norm(u, axis=1); m = nbr['ok'][:, j] & (r > 1e-3)
        u = u[m] / r[m, None]
        a.append(np.sum(u * e_ego[m], 1)); b.append(np.sum(u * nbr['nb_err'][m, j], 1))
    a = np.concatenate(a); b = np.concatenate(b)
    return float(np.corrcoef(a, b)[0, 1]) if a.size > 10 else np.nan

def job(args):
    v, r = args
    fn = f'{CK}/{v}_{r}.json'
    if os.path.exists(fn): return json.load(open(fn))
    p = dict(BASE, **VARIANTS[v]); seed = 4_000_000 + 10_000 * list(VARIANTS).index(v) + r
    rng = np.random.default_rng(seed); sim = H.simulate(rng, p)
    rows = []
    for m in METHODS:
        t0 = time.perf_counter()
        try:
            res = H.run_methods(sim, p, [m]); err, nees = res[m]; met = H.metrics(err, nees); failed = False
        except Exception as ex:
            met = dict(rmse=1e3, median=1e3, p95=1e3, max=1e3, anees=np.nan); failed = True
        met.update(variant=v, run=r, method=m, failed=failed, t_epoch_ms=1e3 * (time.perf_counter() - t0) / sim['t'].size)
        rows.append(met)
    # ego-local vs neighbour-local error correlation along the line of sight
    pos, _c, _h = H.run_filter(sim['ego'], p, "UKFG")
    rho = corr_los(sim, pos - sim['ego']['xy'])
    for row in rows: row['corr_los'] = rho
    json.dump(rows, open(fn, 'w')); return rows

if __name__ == '__main__':
    jobs = [(v, r) for v in VARIANTS for r in range(NRUN)]
    with Pool(2) as P:
        out = [x for rows in P.imap_unordered(job, jobs) for x in rows]
    json.dump(out, open(os.path.join(str(CACHE), 'stress_rows.json'), 'w'))
    print('done', len(out))
