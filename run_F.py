"""Protocol prereg_F.md: F1 (MCC in every vehicle) and F2 (bias sweep)."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybloc_v3 as H
import run_E as E
CK = os.path.join(os.path.dirname(E.CK), 'F_ckpt'); os.makedirs(CK, exist_ok=True)
B = E.B
F2 = {f'b{b}_p{p}': dict(B, nlos_mean=b, p_nlos=p) for b in (0.05, 0.1, 0.2, 0.4, 0.8) for p in (0.15, 0.30)}


def jobs():
    out = []
    eseeds = {(c, r): s for c, r, s in E.seeds()}
    for c in ['E1_all_egoout', 'E1_metal_egoout', 'E3_all_egoout', 'E3_metal_egoout', 'E2_egoout']:
        n = 100 if c.startswith('E2') else 50
        out += [('F1', c, r, eseeds[(c, r)]) for r in range(n)]
    for i, c in enumerate(F2):
        out += [('F2', c, r, 8_000_000 + 10_000 * i + r) for r in range(30)]
    return out


def job(a):
    kind, c, r, seed = a
    fn = f'{CK}/{kind}_{c}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    if kind == 'F1':
        p = dict(E.COND[c], nb_kind='MCC'); methods = ['HybLoc', 'MCC-HybLoc']
    else:
        p = F2[c]; methods = ['UKF+G', 'MCC-UKF', 'HybLoc', 'MCC-HybLoc']
    sim = H.simulate(np.random.default_rng(seed), p); rows = []
    for m in methods:
        try:
            err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err))
        except Exception:
            err, nees, fail = np.full(1200, 1e3), None, True
        err = np.where(np.isfinite(err), err, 1e3)
        mt = H.metrics(err, nees); mt.update(kind=kind, cond=c, run=r, method=m, failed=bool(fail)); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, jobs(), chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(os.path.dirname(CK), 'F_rows.json'), 'w'))
    print('done', len(out))
