"""Runs the pre-registered post hoc additions (prereg_D.md): test set D (empirical errors),
the centralized joint filter, and the posterior CRLB. Checkpoints in $CS_WORKDIR/.cache/ext_ckpt."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import os, sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, str(HERE))
import hybloc_v3 as H, hybloc_ext as E

CFG = json.load(open(HERE / 'v3_config.json'))
BASE = dict(H.P0, tau=CFG['tau'], mcc_sigma=CFG['mcc_sigma'], ci_strict=CFG['ci_strict'])
CK = os.path.join(str(CACHE), 'ext_ckpt'); os.makedirs(CK, exist_ok=True)

los = np.load(POOLS / 'los_tdoa_err.npy')
LOS = (los - np.median(los)) / np.sqrt(2)
NB = np.load(POOLS / 'nlos_bias.npz')
EMP_ALL = dict(los=LOS, nlos=[NB[k] for k in sorted(NB.files)])
EMP_MET = dict(los=LOS, nlos=[NB['metal']])
D_COND = {
    'all_nominal': dict(BASE, emp=EMP_ALL), 'all_heavy': dict(BASE, emp=EMP_ALL, p_nlos=0.30),
    'all_egoout': dict(BASE, emp=EMP_ALL, outage=(50, 80), outage_ego_only=True),
    'metal_nominal': dict(BASE, emp=EMP_MET), 'metal_heavy': dict(BASE, emp=EMP_MET, p_nlos=0.30),
    'metal_egoout': dict(BASE, emp=EMP_MET, outage=(50, 80), outage_ego_only=True)}
D_METHODS = ["EKF", "UKF", "MCC-UKF", "UKF+G", "CI-accept", "HybLoc"]
NET = {'nominal': dict(BASE), 'full_outage': dict(BASE, outage=(50, 80)),
       'ego_outage': dict(BASE, outage=(50, 80), outage_ego_only=True)}
CR_METHODS = ["EKF", "UKF", "UKF+G", "MCC-UKF"]


def job(a):
    kind, name, r, seed = a
    fn = f'{CK}/{kind}_{name}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    rows = []
    if kind == 'D':
        p = D_COND[name]; sim = H.simulate(np.random.default_rng(seed), p)
        for m in D_METHODS:
            try:
                err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err))
            except Exception:
                err, nees, fail = np.full(1200, 1e3), None, True
            err = np.where(np.isfinite(err), err, 1e3)
            mt = H.metrics(err, nees); mt.update(kind=kind, cond=name, run=r, method=m, failed=bool(fail)); rows.append(mt)
    elif kind == 'CEN':
        err, nees = E.run_central(np.random.default_rng(seed), NET[name])
        for v in range(err.shape[1]):
            e = err[:, v]
            rows.append(dict(kind=kind, scenario=name, run=r, mode='central', vehicle=v, p95=float(np.percentile(e, 95)),
                             median=float(np.median(e)), max=float(e.max()), rmse=float(np.sqrt(np.mean(e ** 2))),
                             anees=float(np.nanmean(nees[:, v]))))
    elif kind == 'CR':
        p = dict(BASE, p_nlos=0.0) if name == 'nolos' else dict(BASE)
        sim = H.simulate(np.random.default_rng(seed), p)
        b = E.pcrlb(sim['ego'], p, los_only=(name != 'nolos'))
        out = dict(kind=kind, cond=name, run=r, bound=b.tolist())
        for m in CR_METHODS:
            err, _ = H.run_methods(sim, p, [m])[m]
            out[m] = np.where(np.isfinite(err), err, 1e3).tolist()
        rows.append(out)
    json.dump(rows, open(fn, 'w'))
    return rows


if __name__ == '__main__':
    jobs = []
    for i, c in enumerate(D_COND):
        jobs += [('D', c, r, 5_000_000 + 10_000 * i + r) for r in range(50)]
    for i, s in enumerate(NET):
        jobs += [('CEN', s, r, 3_000_000 + 10_000 * i + r) for r in range(50)]
    jobs += [('CR', 'nolos', r, 2_500_000 + r) for r in range(30)]
    jobs += [('CR', 'nominal_oracle', r, 2_000_000 + r) for r in range(30)]
    t0 = time.time()
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, jobs, chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(str(CACHE), 'ext_rows.json'), 'w'))
    print('done', len(out), round(time.time() - t0), 's')
