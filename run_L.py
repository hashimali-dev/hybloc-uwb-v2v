"""Test set L (protocol prereg_L.md, part L2): network simulation with real V2V residuals from LUCOOP.
Usage: python run_L.py <pools.npz from analyse_L1.py>. Checkpoints in $HYBLOC_CACHE/L_ckpt."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybloc_v3 as H
import run_ext as R

from paths import CACHE
CK = os.path.join(os.environ.get('HYBLOC_CACHE', str(CACHE)), 'L_ckpt')
os.makedirs(CK, exist_ok=True)
Z = np.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'L_v2v_pools.npz'))
POOLS = {}
for k in sorted(Z.files):
    POOLS.setdefault(k.split('__')[0], []).append(Z[k])
B = R.BASE
EGO = dict(outage=(50, 80), outage_ego_only=True)
# (condition, params, seed index i, runs)
COND = [
    ('ego_block', dict(B, v2v_pool=POOLS['main'], v2v_pool_mode='block', **EGO), 0, 100),
    ('ego_iid', dict(B, v2v_pool=POOLS['main'], v2v_pool_mode='iid', **EGO), 1, 100),
    ('nom_block', dict(B, v2v_pool=POOLS['main'], v2v_pool_mode='block'), 2, 100),
    ('nom_iid', dict(B, v2v_pool=POOLS['main'], v2v_pool_mode='iid'), 3, 100),
    ('ego_gauss', dict(B, **EGO), 0, 100),                      # same seeds as ego_block (paired)
    ('nom_gauss', dict(B), 2, 100),                             # same seeds as nom_block (paired)
    ('ego_p105', dict(B, v2v_pool=POOLS['p105'], v2v_pool_mode='block', **EGO), 0, 50),
    ('ego_p104', dict(B, v2v_pool=POOLS['p104'], v2v_pool_mode='block', **EGO), 0, 50),
    ('ego_allrange', dict(B, v2v_pool=POOLS['allrange'], v2v_pool_mode='block', **EGO), 0, 50)]
if 'allepoch' in POOLS:                                         # exploratory (not in the protocol)
    COND.append(('X_ego_allepoch', dict(B, v2v_pool=POOLS['allepoch'], v2v_pool_mode='block', **EGO), 0, 100))
METHODS = ["UKF+G", "MCC-UKF", "CI-accept", "HybLoc", "MCC-HybLoc", "MCC-SF-HybLoc"]
CD = {c: (p, i, n) for c, p, i, n in COND}


def job(a):
    c, r = a
    fn = f'{CK}/{c}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    p, i, _ = CD[c]
    seed = 10_000_000 + 10_000 * i + r
    sim = H.simulate(np.random.default_rng(seed), p); rows = []
    for m in METHODS:
        try:
            H.MCC_LAST["fallbacks"] = 0
            err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err)); exc = None
        except Exception as ex:
            err, nees, fail, exc = np.full(1200, 1e3), None, True, repr(ex)[:200]
        err = np.where(np.isfinite(err), err, 1e3)
        mt = H.metrics(err, nees); mt.update(cond=c, run=r, seed=seed, method=m, failed=bool(fail), exc=exc); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    todo = [(c, r) for c, _, _, n in COND for r in range(n)]
    if len(sys.argv) > 2 and sys.argv[2] == 'smoke':
        import time; t0 = time.time(); CK0 = CK
        p = dict(B, v2v_pool=POOLS['main'], v2v_pool_mode='block', **EGO)
        sim = H.simulate(np.random.default_rng(123), p)
        for m in METHODS: H.run_methods(sim, p, [m])
        print('smoke seconds', round(time.time() - t0, 1), 'runs', len(todo)); sys.exit()
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, todo, chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(os.path.dirname(CK), 'L_rows.json'), 'w'))
