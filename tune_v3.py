"""Tuning set (seeds 900000+). At tuning time the cooperative estimator was CI-based; this script
reproduces that tuning with the CI fusion written out explicitly (the current 'HybLoc' method is the
loop-free design and ignores ci_strict and tau). It also selects the MCC-UKF kernel width."""
from paths import HERE, WORK, CACHE, RESULTS, POOLS, PUBLISHED
import numpy as np, itertools, json, sys, os
from multiprocessing import Pool
exec(open(HERE / 'hybloc_v3.py').read())
SC={'nominal':dict(P0),'full_outage':dict(P0,outage=(50,80)),'ego_outage':dict(P0,outage=(50,80),outage_ego_only=True),'heavy':dict(P0,p_nlos=0.3)}
CFG=[('ci_strict',True,np.inf),('ci',False,np.inf),('ci',False,0.5),('ci',False,0.2),('ci',False,0.1),('ci',False,0.05)]
def job(args):
    sc,r=args
    pp=SC[sc]; sim=simulate(np.random.default_rng(900000+r),pp)
    out={}
    for name,strict,tau in CFG:
        q=dict(pp,ci_strict=strict,tau=tau)
        v2v = 'ci' if not np.isfinite(tau) else 'ci_sel'
        pos, cov, _ = run_filter(sim['ego'], q, 'UKFG', sim['nbr'], v2v)
        e = pos - sim['ego']['xy']; err = np.hypot(*e.T)
        nees = np.einsum('ki,kij,kj->k', e, np.linalg.inv(cov + 1e-12*np.eye(2)), e)
        out[f'{name}|{tau}']=metrics(err,nees)
    for m in ['MCC-UKF']:
        for sg in (1.0,2.0,4.0):
            q=dict(pp,mcc_sigma=sg); err,nees=run_methods(sim,q,[m])[m]; out[f'mcc|{sg}']=metrics(err,nees)
    return sc,r,out
if __name__=='__main__':
    jobs=[(sc,r) for sc in SC for r in range(15)]
    with Pool(2) as pl: res=pl.map(job,jobs)
    json.dump(res,open(str(CACHE / 'tune_v3.json'),'w'))
    print('done',len(res))
