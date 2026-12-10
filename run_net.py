"""Full-network experiment (all vehicles cooperate), test set B seeds 3,000,000+."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import numpy as np, json, os, time
from multiprocessing import Pool
exec(open(HERE / 'hybloc_v3.py').read())
CFG = json.load(open(HERE / 'v3_config.json'))
BASE = dict(P0, mcc_sigma=CFG['mcc_sigma'])
SC = {'nominal': dict(BASE), 'full_outage': dict(BASE, outage=(50, 80)),
      'ego_outage': dict(BASE, outage=(50, 80), outage_ego_only=True)}
MODES = ['none', 'naive', 'ci', 'hybloc']
def job(a):
    sc, r, seed = a; rows = []
    for mode in MODES:
        try:
            err, nees = simulate_network(np.random.default_rng(seed), SC[sc], mode); fail = False
        except Exception:
            err = np.full((1200, 4), 1e3); nees = np.full((1200, 4), np.nan); fail = True
        for v in range(err.shape[1]):
            e = err[:, v]
            rows.append(dict(scenario=sc, run=r, mode=mode, vehicle=v, p95=float(np.percentile(e, 95)),
                             median=float(np.median(e)), max=float(e.max()), rmse=float(np.sqrt(np.mean(e ** 2))),
                             anees=float(np.nanmean(nees[:, v])), failed=fail))
    return rows
if __name__ == '__main__':
    jobs = [(sc, r, 3_000_000 + 10_000 * i + r) for i, sc in enumerate(SC) for r in range(50)]
    ck = os.environ['CS_WORKDIR'] + '/.cache/net_ckpt'; os.makedirs(ck, exist_ok=True)
    done = {f[:-5] for f in os.listdir(ck) if f.endswith('.json')}
    todo = [j for j in jobs if f'{j[0]}_{j[1]}' not in done]
    print('to do', len(todo), flush=True); t0 = time.time()
    with Pool(2) as pl:
        for n, rr in enumerate(pl.imap_unordered(job, todo, chunksize=1), 1):
            tag = f"{rr[0]['scenario']}_{rr[0]['run']}"
            json.dump(rr, open(f'{ck}/{tag}.json.tmp', 'w')); os.replace(f'{ck}/{tag}.json.tmp', f'{ck}/{tag}.json')
            if n % 25 == 0: print(n, '/', len(todo), f'{time.time()-t0:.0f}s', flush=True)
    rows = []
    for f in os.listdir(ck):
        if f.endswith('.json'): rows += json.load(open(f'{ck}/{f}'))
    json.dump(rows, open(os.environ['CS_WORKDIR'] + '/.cache/net_rows.json', 'w'))
    print('done', len(rows))
