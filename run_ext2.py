"""Additions after the second internal review (NOT pre-registered; reported as exploratory):
(i) centralized reference with the decentralized estimators' beacon-loss pattern (matched information),
(ii) MCC-HybLoc: MCC-UKF anchor update + HybLoc's loop-free V2V update, on test sets B (core) and D."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, str(HERE))
import hybloc_v3 as H, hybloc_ext as E
import run_ext as R
CK = os.path.join(str(CACHE), 'ext2_ckpt'); os.makedirs(CK, exist_ok=True)
CORE = {'nominal': dict(R.BASE), 'heavy_nlos': dict(R.BASE, p_nlos=0.30), 'full_outage': dict(R.BASE, outage=(50, 80)),
        'ego_outage': dict(R.BASE, outage=(50, 80), outage_ego_only=True)}


def mcc_hyb(sim, p):
    pos, cov, _ = H.run_filter(sim['ego'], p, "MCC", sim['nbr'], "naive")
    e = pos - sim['ego']['xy']; err = np.hypot(*e.T)
    nees = np.einsum('ki,kij,kj->k', e, np.linalg.inv(cov + 1e-12 * np.eye(2)), e)
    return np.where(np.isfinite(err), err, 1e3), nees


def job(a):
    kind, name, r, seed = a
    fn = f'{CK}/{kind}_{name}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    rows = []
    if kind == 'CENM':
        err, nees = E.run_central(np.random.default_rng(seed), R.NET[name], matched=True)
        for v in range(err.shape[1]):
            e = err[:, v]
            rows.append(dict(kind=kind, scenario=name, run=r, mode='central_matched', vehicle=v, p95=float(np.percentile(e, 95)),
                             median=float(np.median(e)), max=float(e.max()), rmse=float(np.sqrt(np.mean(e ** 2))),
                             anees=float(np.nanmean(nees[:, v]))))
    else:
        p = R.D_COND[name] if kind == 'MHD' else CORE[name]
        sim = H.simulate(np.random.default_rng(seed), p)
        err, nees = mcc_hyb(sim, p)
        mt = H.metrics(err, nees); mt.update(kind=kind, cond=name, run=r, method='MCC-HybLoc'); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    jobs = []
    for i, s in enumerate(R.NET):
        jobs += [('CENM', s, r, 3_000_000 + 10_000 * i + r) for r in range(50)]
    for i, c in enumerate(R.D_COND):
        jobs += [('MHD', c, r, 5_000_000 + 10_000 * i + r) for r in range(50)]
    for i, c in enumerate(CORE):
        jobs += [('MHB', c, r, 2_000_000 + 10_000 * i + r) for r in range(100)]
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, jobs, chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(str(CACHE), 'ext2_rows.json'), 'w'))
    print('done', len(out))
