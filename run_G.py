"""Protocol prereg_G.md: G1 design phase, G2 test phase (run with --test X). G3 is in run_G3.py."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybloc_v3 as H
import run_ext as R

CK = os.path.join(os.path.dirname(os.path.abspath(R.CK)), 'G_ckpt'); os.makedirs(CK, exist_ok=True)
B = R.BASE
EGO = dict(outage=(50, 80), outage_ego_only=True)
G1 = {'syn_heavy': dict(B, p_nlos=0.30), 'syn_b08': dict(B, nlos_mean=0.8), 'syn_nominal': dict(B),
      'meas_metal_nominal': dict(B, emp=R.EMP_MET), 'meas_all_heavy': dict(B, emp=R.EMP_ALL, p_nlos=0.30)}
G2 = {'syn_nominal': dict(B), 'syn_heavy': dict(B, p_nlos=0.30), 'syn_b08_p15': dict(B, nlos_mean=0.8),
      'syn_b08_p30': dict(B, nlos_mean=0.8, p_nlos=0.30),
      'meas_all_nominal': dict(B, emp=R.EMP_ALL), 'meas_all_heavy': dict(B, emp=R.EMP_ALL, p_nlos=0.30),
      'meas_all_egoout': dict(B, emp=R.EMP_ALL, **EGO), 'meas_metal_nominal': dict(B, emp=R.EMP_MET),
      'meas_metal_heavy': dict(B, emp=R.EMP_MET, p_nlos=0.30), 'meas_metal_egoout': dict(B, emp=R.EMP_MET, **EGO)}


def job(a):
    phase, c, r, seed, methods = a
    tag = phase if phase == 'G1' else phase + '_' + [m for m in methods if m.endswith('-HybLoc') and m != 'MCC-HybLoc'][0]
    fn = f'{CK}/{tag}_{c}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    p = (G1 if phase == 'G1' else G2)[c]
    sim = H.simulate(np.random.default_rng(seed), p); rows = []
    for m in methods:
        exc = ''
        try:
            err, nees = H.run_methods(sim, p, [m])[m]; fail = not np.all(np.isfinite(err))
        except Exception as ex:
            err, nees, fail, exc = np.full(1200, 1e3), None, True, repr(ex)
        fb = H.MCC_LAST['fallbacks'] if m.startswith(('MCC-F', 'MCC-SF')) else 0
        err = np.where(np.isfinite(err), err, 1e3)
        mt = H.metrics(err, nees); mt.update(phase=phase, cond=c, run=r, method=m, failed=bool(fail), exception=exc, fallbacks=int(fb)); rows.append(mt)
    json.dump(rows, open(fn, 'w'))
    return rows


def g1_jobs():
    ms = ['MCC-UKF', 'MCC-S', 'MCC-F', 'MCC-SF']
    return [('G1', c, r, 9_000_000 + 10_000 * i + r, ms) for i, c in enumerate(G1) for r in range(50)]


def g2_jobs(X):
    ms = ['HybLoc', 'MCC-HybLoc', f'MCC-{X}-HybLoc', 'MCC-UKF', f'MCC-{X}']
    out = []
    for i, c in enumerate(G2):
        n = 100 if c.startswith('syn') else 50
        out += [('G2', c, r, 9_500_000 + 10_000 * i + r, ms) for r in range(n)]
    return out


if __name__ == '__main__':
    if '--test' in sys.argv:
        X = sys.argv[sys.argv.index('--test') + 1]; jobs = g2_jobs(X); name = 'G2_rows.json'
    else:
        jobs = g1_jobs(); name = 'G1_rows.json'
    with Pool(2) as pl:
        out = [x for rows in pl.imap_unordered(job, jobs, chunksize=1) for x in rows]
    json.dump(out, open(os.path.join(os.path.dirname(CK), name), 'w'))
    print('done', len(out))
