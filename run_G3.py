"""Protocol G3: network PCRLB vs ego RMSE of none / naive / hybloc / central on network runs."""
import os, sys, json, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybloc_v3 as H, hybloc_ext as E, run_ext as R
CK = os.path.join(os.path.dirname(os.path.abspath(R.CK)), 'G3_ckpt'); os.makedirs(CK, exist_ok=True)


def job(a):
    s, r, seed = a
    fn = f'{CK}/{s}_{r}.json'
    if os.path.exists(fn):
        return json.load(open(fn))
    p = R.NET[s]
    out = dict(scenario=s, run=r, bound_los=E.pcrlb_network(np.random.default_rng(seed), p).tolist(),
               bound_all=E.pcrlb_network(np.random.default_rng(seed), p, los_only=False).tolist(),
               bound_nov2v=E.pcrlb_network(np.random.default_rng(seed), p, v2v=False).tolist())
    for mode in ['none', 'naive', 'hybloc']:
        err, _ = H.simulate_network(np.random.default_rng(seed), p, mode); out[mode] = np.where(np.isfinite(err[:, 0]), err[:, 0], 1e3).tolist()
    err, _ = E.run_central(np.random.default_rng(seed), p); out['central'] = err[:, 0].tolist()
    json.dump(out, open(fn, 'w')); return out


if __name__ == '__main__':
    jobs = [(s, r, 3_000_000 + 10_000 * i + r) for i, s in enumerate(R.NET) for r in range(30)]
    with Pool(2) as pl:
        out = list(pl.imap_unordered(job, jobs, chunksize=1))
    json.dump(out, open(os.path.join(os.path.dirname(CK), 'G3_rows.json'), 'w')); print('done', len(out))
