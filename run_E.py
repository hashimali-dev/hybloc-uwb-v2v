"""Test set E (protocol prereg_E.md): confirmation of MCC-HybLoc, block-resampled measured errors,
Huber-UKF baseline. Checkpoints in work/.cache/E_ckpt."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import CACHE as _C, POOLS as _P
import hybloc_v3 as H
import run_ext as R

CK = os.path.join(str(_C), 'E_ckpt')
os.makedirs(CK, exist_ok=True)
POOLS = str(_P)
Z = np.load(os.path.join(POOLS, 'seq_pools.npz'))
LOSF = [Z[k] for k in sorted(Z.files) if k.startswith('los_')]
MATS = sorted({k.split('_')[1] for k in Z.files if k.startswith('nlos_')})
NLOSF = {m: [Z[k] for k in sorted(Z.files) if k.startswith(f'nlos_{m}_')] for m in MATS}
BLK_ALL = dict(los=LOSF, nlos=[NLOSF[m] for m in MATS])
BLK_MET = dict(los=LOSF, nlos=[NLOSF['metal']])
B = R.BASE
EGO = dict(outage=(50, 80), outage_ego_only=True)
COND = {
    'E1_all_nominal': dict(B, emp=R.EMP_ALL), 'E1_all_heavy': dict(B, emp=R.EMP_ALL, p_nlos=0.30),
    'E1_all_egoout': dict(B, emp=R.EMP_ALL, **EGO), 'E1_metal_nominal': dict(B, emp=R.EMP_MET),
    'E1_metal_heavy': dict(B, emp=R.EMP_MET, p_nlos=0.30), 'E1_metal_egoout': dict(B, emp=R.EMP_MET, **EGO),
    'E2_nominal': dict(B), 'E2_heavy': dict(B, p_nlos=0.30), 'E2_fullout': dict(B, outage=(50, 80)), 'E2_egoout': dict(B, **EGO),
    'E3_all_nominal': dict(B, emp_block=BLK_ALL), 'E3_all_heavy': dict(B, emp_block=BLK_ALL, p_nlos=0.30),
    'E3_all_egoout': dict(B, emp_block=BLK_ALL, **EGO), 'E3_metal_nominal': dict(B, emp_block=BLK_MET),
    'E3_metal_heavy': dict(B, emp_block=BLK_MET, p_nlos=0.30), 'E3_metal_egoout': dict(B, emp_block=BLK_MET, **EGO)}
METHODS = ["UKF+G", "MCC-UKF", "Huber-UKF", "CI-accept", "HybLoc", "MCC-HybLoc"]


def seeds():
    out = []
    e1 = [c for c in COND if c.startswith('E1')]; e2 = [c for c in COND if c.startswith('E2')]; e3 = [c for c in COND if c.startswith('E3')]
    for i, c in enumerate(e1): out += [(c, r, 6_000_000 + 10_000 * i + r) for r in range(50)]
    for i, c in enumerate(e2): out += [(c, r, 6_500_000 + 10_000 * i + r) for r in range(100)]
    for i, c in enumerate(e3): out += [(c, r, 7_000_000 + 10_000 * i + r) for r in range(50)]
    return out


def job(a):
    c, r, seed = a
    fn = f'{CK}/{c}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    p = COND[c]; sim = H.simulate(np.random.default_rng(seed), p); rows = []
    for m in METHODS:
        try:
            err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err))
        except Exception:
            err, nees, fail = np.full(1200, 1e3), None, True
        err = np.where(np.isfinite(err), err, 1e3)
        mt = H.metrics(err, nees); mt.update(cond=c, run=r, method=m, failed=bool(fail)); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, seeds(), chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(os.path.dirname(CK), 'E_rows.json'), 'w'))
    print('done', len(out))
