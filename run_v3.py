"""Final HybLoc study on test set B (seeds 2,000,000+), independent of tuning seeds (900,000+) and of test set A (0+) used during design iterations."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import numpy as np, json, os, time, sys, pickle
from multiprocessing import Pool
exec(open(HERE / 'hybloc_v3.py').read())
CFG = json.load(open(HERE / 'v3_config.json'))          # tuned tau, mcc_sigma, ci_strict
BASE = dict(P0, tau=CFG['tau'], mcc_sigma=CFG['mcc_sigma'], ci_strict=CFG['ci_strict'])
CACHE = str(CACHE)
CORE = {'nominal': dict(BASE), 'heavy_nlos': dict(BASE, p_nlos=0.30),
        'full_outage': dict(BASE, outage=(50, 80)),
        'ego_outage': dict(BASE, outage=(50, 80), outage_ego_only=True)}
SWM = ["UKF", "MCC-UKF", "UKF+G", "CI-accept", "HybLoc"]
SWEEPS = {}
for v in (0.0, 0.05, 0.15, 0.30, 0.45):
    SWEEPS[f'nlos|{v}'] = dict(BASE, p_nlos=v)
for lat, loss in ((0, 0.0), (1, 0.1), (3, 0.3), (5, 0.5)):
    SWEEPS[f'latloss|{lat}|{loss}'] = dict(BASE, outage=(50, 80), outage_ego_only=True, latency=lat, loss=loss)
for n in (0, 1, 3, 6):
    SWEEPS[f'nnb|{n}'] = dict(BASE, outage=(50, 80), outage_ego_only=True, n_nb=n)
for f in (0.5, 1.0, 2.0):
    SWEEPS[f'mis|{f}'] = dict(BASE, mis=f)


def job(a):
    group, name, r, seed = a
    pp = CORE[name] if group == 'core' else SWEEPS[name]
    sim = simulate(np.random.default_rng(seed), pp)
    methods = ALL if group == 'core' else SWM
    rows = []; keep = {}
    for m in methods:
        t0 = time.perf_counter()
        try:
            err, nees = run_methods(sim, pp, [m])[m]
            failed = not np.all(np.isfinite(err))
        except Exception:
            err, nees, failed = np.full(1200, 1e3), None, True
        err = np.where(np.isfinite(err), err, 1e3)
        dt = (time.perf_counter() - t0) / len(err)
        mt = metrics(err, nees); mt.update(group=group, scenario=name, run=r, method=m, t_epoch_ms=1e3 * dt, failed=bool(failed))
        rows.append(mt)
        if group == 'core':
            keep[m] = err.astype(np.float32)
    return rows, (name, r, keep) if group == 'core' else None


if __name__ == '__main__':
    jobs = []
    for i, name in enumerate(CORE):
        jobs += [('core', name, r, 2_000_000 + 10_000 * i + r) for r in range(100)]
    for i, name in enumerate(SWEEPS):
        jobs += [('sweep', name, r, 2_500_000 + 10_000 * i + r) for r in range(30)]
    ck = CACHE + '/v3B_ckpt'; os.makedirs(ck, exist_ok=True)
    done = {f[:-5] for f in os.listdir(ck) if f.endswith('.json')}
    todo = [j for j in jobs if f'{j[0]}_{j[1].replace("|", "_")}_{j[2]}' not in done]
    print('to do', len(todo), 'of', len(jobs), flush=True)
    t0 = time.time()
    with Pool(2) as pl:
        for n_done, (rr, kp) in enumerate(pl.imap_unordered(job, todo, chunksize=1), 1):
            g, nm, rn = rr[0]['group'], rr[0]['scenario'], rr[0]['run']
            tag = f'{g}_{nm.replace("|", "_")}_{rn}'
            if kp:
                np.savez_compressed(f'{ck}/{tag}.npz', **kp[2])
            json.dump(rr, open(f'{ck}/{tag}.json.tmp', 'w')); os.replace(f'{ck}/{tag}.json.tmp', f'{ck}/{tag}.json')
            if n_done % 50 == 0:
                print(n_done, '/', len(todo), f'{time.time() - t0:.0f}s', flush=True)
    rows = []; pooled = {}
    for f in sorted(os.listdir(ck)):
        if f.endswith('.json'):
            rows += json.load(open(f'{ck}/{f}'))
        if f.endswith('.npz') and f.startswith('core_'):
            parts = f[:-4].split('_'); rn = int(parts[-1]); nm = '_'.join(parts[1:-1])
            pooled.setdefault(nm, {})[rn] = dict(np.load(f'{ck}/{f}'))
    json.dump(rows, open(CACHE + '/v3B_rows.json', 'w'))
    pickle.dump(pooled, open(CACHE + '/v3B_pooled.pkl', 'wb'))
    print('done', len(rows), f'{time.time() - t0:.0f}s')
