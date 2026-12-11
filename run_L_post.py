"""Protocol L, post hoc sensitivity analyses S1-S3 (prereg_L.md, exploratory). Usage: python run_L_post.py <pools.npz>"""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybloc_v3 as H
import run_ext as R
from paths import CACHE
CK = os.path.join(os.environ.get('HYBLOC_CACHE', str(CACHE)), 'Lpost_ckpt')
os.makedirs(CK, exist_ok=True)
Z = np.load(sys.argv[1])
MAIN = [Z[k] for k in sorted(Z.files) if k.startswith('main__')]
B = R.BASE; EGO = dict(outage=(50, 80), outage_ego_only=True)
COND = [('S1_offset_only', dict(B, v2v_offsets=[-0.058238, 0.093057], **EGO), 100),
        ('S2_no_gross', dict(B, v2v_pool=[s for i, s in enumerate(MAIN) if i != 5], v2v_pool_mode='block', **EGO), 100)]
COND += [(f'S3_loo{j}', dict(B, v2v_pool=[s for i, s in enumerate(MAIN) if i != j], v2v_pool_mode='block', **EGO), 50) for j in range(len(MAIN))]
METHODS = ["UKF+G", "HybLoc", "MCC-HybLoc"]
CD = {c: p for c, p, n in COND}


def job(a):
    c, r = a
    fn = f'{CK}/{c}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    p = CD[c]; seed = 10_000_000 + r                     # seeds of ego_block / ego_gauss (paired)
    sim = H.simulate(np.random.default_rng(seed), p); rows = []
    for m in METHODS:
        try:
            err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err))
        except Exception as ex:
            err, nees, fail = np.full(1200, 1e3), None, True
        err = np.where(np.isfinite(err), err, 1e3)
        mt = H.metrics(err, nees); mt.update(cond=c, run=r, seed=seed, method=m, failed=bool(fail)); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[2] == 'regress':      # regression: ego_gauss run 0 must equal the published checkpoint
        p = dict(B, **EGO); sim = H.simulate(np.random.default_rng(10_000_000), p)
        print('HybLoc p95', H.metrics(*H.run_methods(sim, p, ['HybLoc'])['HybLoc'])['p95']); sys.exit()
    todo = [(c, r) for c, _, n in COND for r in range(n)]
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, todo, chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(os.path.dirname(CK), 'Lpost_rows.json'), 'w'))
