"""Protocol L, part L1 (prereg_L.md): real vehicular UWB range residuals from LUCOOP.
Usage: python analyse_L1.py <lucoop_extract_dir> <out_dir>
The extract dir holds the unzipped UWB/UWB.zip, Trajectories/Vehicle{1,2}.zip and Updates' Trajectories/Vehicle3.zip,
Transformations/Vehicle{1,2,3}.zip, as UWB_UWB/, Trajectories_VehicleK/, Transformations_VehicleK/."""
import os, sys, json, numpy as np, pandas as pd

X, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
VEH = {205: 1, 105: 2, 104: 3}
STATIC = {}
for line in open(f'{X}/UWB_UWB/UWB/Locations_static_UWB_units.txt'):
    if line.strip() and not line.startswith('#'):
        i, e, n, h = line.split(','); STATIC[int(i)] = np.array([float(e), float(n), float(h)])


def lever(v, name):
    vals = [float(l) for l in open(f'{X}/Transformations_Vehicle{v}/Vehicle{v}/VEHICLE{v}_{name}2Platform.csv')
            if l.strip() and not l.startswith('#')]
    return np.array(vals)


def traj(v):
    d = np.loadtxt(f'{X}/Trajectories_Vehicle{v}/Vehicle{v}/VEHICLE{v}_ICP_based.txt', delimiter=',', comments='#')
    t, xyz, rpy = d[:, 1], d[:, 2:5], np.radians(d[:, 5:8])
    o = np.argsort(t)
    return t[o], xyz[o], np.unwrap(rpy[o], axis=0)


def rot(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


TR = {v: traj(v) for v in (1, 2, 3)}
LEV = {v: lever(v, 'UWB') for v in (1, 2, 3)}


def antenna(v, tq, lev=None):
    t, xyz, rpy = TR[v]
    lev = LEV[v] if lev is None else lev
    pos = np.stack([np.interp(tq, t, xyz[:, k]) for k in range(3)], 1)
    ang = np.stack([np.interp(tq, t, rpy[:, k]) for k in range(3)], 1)
    R = rot(ang[:, 0], ang[:, 1], ang[:, 2])
    j = np.clip(np.searchsorted(t, tq), 1, t.size - 1)
    gap = np.minimum(np.abs(t[j] - tq), np.abs(t[j - 1] - tq))
    inside = (tq >= t[0]) & (tq <= t[-1]) & (gap <= 0.2)
    return pos + np.einsum('nij,j->ni', R, lev), inside


# ---- truth check: vehicle 1 ICP + prism lever arm vs total station
ts = np.vstack([np.loadtxt(f, delimiter=',', comments='#')
                for f in sorted(__import__('glob').glob(f'{X}/Trajectories_Vehicle1/Vehicle1/Total station/Round*.txt'))])
pr, inside = antenna(1, ts[:, 3], lever(1, 'Prism'))
d = pr[inside] - ts[inside, :3]
dh, d3 = np.hypot(d[:, 0], d[:, 1]), np.linalg.norm(d, axis=1)
def tstat(d):
    dh, d3 = np.hypot(d[:, 0], d[:, 1]), np.linalg.norm(d, axis=1)
    return dict(n=int(len(d)), h_median=float(np.median(dh)), h_rms=float(np.sqrt(np.mean(dh ** 2))),
                h_p95=float(np.percentile(dh, 95)), d3_rms=float(np.sqrt(np.mean(d3 ** 2))),
                mean_dE=float(d[:, 0].mean()), mean_dN=float(d[:, 1].mean()), mean_dU=float(d[:, 2].mean()))


truth = dict(v1_total_station=tstat(d))
# deviation (prereg_L.md): the README drawing places the prism ahead of the platform origin, so the file's sign is reversed
pr2, in2_ = antenna(1, ts[:, 3], -lever(1, 'Prism'))
truth['v1_total_station_reversed_prism_sign'] = tstat(pr2[in2_] - ts[in2_, :3])
# vehicle 2: INS trajectory (platform origin) vs ICP
ins = np.loadtxt(f'{X}/Trajectories_Vehicle2/Vehicle2/VEHICLE2_INS_utm.txt', comments='#', usecols=(0, 1, 2, 3))
p2, in2 = antenna(2, ins[:, 0], np.zeros(3))
truth['v2_ins'] = tstat(p2[in2] - ins[in2, 1:4])
# vehicle 3: MMS trajectory (RIEGL origin) vs ICP + RIEGL2Platform translation
mms = np.loadtxt(f'{X}/Trajectories_Vehicle3/Vehicle3/VEHICLE3_MMS_trajectory.txt', delimiter=',', comments='#', usecols=(0, 1, 2, 3))[::20]
Trg = np.array([[float(x) for x in l.split(',')] for l in open(f'{X}/Transformations_Vehicle3/Vehicle3/VEHICLE3_RIEGL2Platform.csv') if not l.startswith('#') and l.strip()])
p3, in3 = antenna(3, mms[:, 0], Trg[:3, 3])
truth['v3_mms'] = tstat(p3[in3] - mms[in3, 1:4])

# ---- ranges
u = pd.read_csv(f'{X}/UWB_UWB/UWB/UWB.csv', skipinitialspace=True)
u.columns = [c.strip() for c in u.columns]
parts = []
for k in range(1, 10):
    p = u[['ID_Rover', 'Start Time (GPS)', f'ID_AP {k}', f'Range Status {k}', f'deltaT {k}(PC)', f'Range_AP {k}(m)']].copy()
    p.columns = ['rover', 't0', 'ap', 'status', 'dt', 'range']; parts.append(p)
L = pd.concat(parts, ignore_index=True)
n_raw = len(L)
L = L[(L.status == 0) & (L.range > 0)]
n_ok = len(L)
L = L[L.ap.isin(list(VEH) + list(STATIC))].copy()
n_known = len(L)
L['t'] = L.t0 + L.dt
L['kind'] = np.where(L.ap.isin(list(VEH)), 'V2V', 'V2X')


def residuals(off):
    tq = L.t.values + off
    a, ina = antenna(VEH[205], tq)
    b = np.full_like(a, np.nan); inb = np.ones(len(L), bool)
    for ap, v in ((105, 2), (104, 3)):
        m = (L.ap == ap).values
        bb, ii = antenna(v, tq[m]); b[m] = bb; inb[m] = ii
    for ap, xyz in STATIC.items():
        m = (L.ap == ap).values; b[m] = xyz
    dd = a - b
    true = np.sqrt((dd[:, 0] ** 2 + dd[:, 1] ** 2) / KUTM ** 2 + dd[:, 2] ** 2)   # UTM grid -> ground distance
    return L.range.values - true, true, ina & inb


E_mean = np.mean([v[1][:, 0].mean() for v in TR.values()])
KUTM = 0.9996 * (1 + (E_mean - 500000.0) ** 2 / (2 * 6381000.0 ** 2))
offs = {}
for off in (0.0, -18.0, 18.0):
    e, tr, ok = residuals(off)
    offs[off] = dict(median_abs=float(np.median(np.abs(e[ok]))), n=int(ok.sum()))
best = min(offs, key=lambda o: offs[o]['median_abs'])
if offs[best]['median_abs'] >= 1.0:
    json.dump(dict(offsets=offs, verdict='unusable: no offset with median |e| < 1 m'), open(f'{OUT}/L1_summary.json', 'w'), indent=1)
    sys.exit('data unusable under the stop rule')
e, tr, ok = residuals(best)
e2, tr2, _ = residuals(best + 0.05)
L['res'], L['true'], L['ok'], L['rate'] = e, tr, ok, (tr2 - tr) / 0.05
A = L[L.ok].sort_values('t').reset_index(drop=True)          # all epochs (diagnostic)
R = A[np.abs(A.rate) < 0.05].reset_index(drop=True)          # primary: slow range rate


def mbb(x, f, rng, B=2000, bl=10):
    n = len(x); k = -(-n // bl); st = rng.integers(0, max(n - bl + 1, 1), (B, k))
    idx = (st[:, :, None] + np.arange(bl)).reshape(B, -1)[:, :n]
    v = np.array([f(x[i]) for i in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def stats(x, rng):
    x = np.asarray(x); mad = 1.4826 * np.median(np.abs(x - np.median(x)))
    return dict(n=int(x.size), median=float(np.median(x)), median_ci=mbb(x, np.median, rng), mean=float(x.mean()),
                sd=float(x.std(ddof=1)), sd_robust=float(mad), sd_robust_ci=mbb(x, lambda y: 1.4826 * np.median(np.abs(y - np.median(y))), rng),
                p05=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)), abs_p95=float(np.percentile(np.abs(x), 95)),
                share_gt_0p3=float(np.mean(np.abs(x) > 0.3)), share_gt_0p5=float(np.mean(np.abs(x) > 0.5)),
                share_gt_1=float(np.mean(np.abs(x) > 1.0)), lag1=float(np.corrcoef(x[:-1], x[1:])[0, 1]) if x.size > 2 else None,
                true_range_min=None, true_range_max=None)


rng = np.random.default_rng(23)
summ = {}
for tag, D in (('slow', R), ('all', A)):
    for key, g in list(D.groupby('kind')) + [(f'pair_205_{a}', D[D.ap == a]) for a in sorted(D.ap.unique())] + \
            [('V2V_le20m', D[(D.kind == 'V2V') & (D.true <= 20)])]:
        if len(g) < 3:
            summ[f'{tag}/{key}'] = dict(n=int(len(g))); continue
        s = stats(g.res.values, rng); s['true_range_min'] = float(g.true.min()); s['true_range_max'] = float(g.true.max())
        summ[f'{tag}/{key}'] = s
slope = {k: float(np.polyfit(A[A.kind == k].rate, A[A.kind == k].res, 1)[0]) for k in ('V2V', 'V2X')}
slope_robust = {k: float(np.polyfit(A[(A.kind == k) & (A.res.abs() < 1)].rate, A[(A.kind == k) & (A.res.abs() < 1)].res, 1)[0])
                for k in ('V2V', 'V2X')}                          # diagnostic: excludes gross errors (|e| >= 1 m)
t1, xyz1 = TR[1][0], TR[1][1]
sp1 = np.r_[0, np.hypot(*np.diff(xyz1[:, :2], axis=0).T) / np.diff(t1)]
slowv = R[R.kind == 'V2V']
share_stationary = float(np.mean(np.interp(slowv.t, t1, sp1) < 0.3))  # slow V2V ranges with vehicle 1 below 0.3 m/s

# V2V pool: contiguous sequences per pair, split at gaps > 3 s
def seqs(g):
    br = np.where(np.diff(g.t.values) > 3.0)[0] + 1
    return [s for s in np.split(g.res.values, br) if s.size >= 5]


V = R[R.kind == 'V2V']
pools = dict(main=[s for ap in (105, 104) for s in seqs(V[(V.ap == ap) & (V.true <= 20)])],
             allrange=[s for ap in (105, 104) for s in seqs(V[V.ap == ap])],
             p105=seqs(V[(V.ap == 105) & (V.true <= 20)]), p104=seqs(V[(V.ap == 104) & (V.true <= 20)]))
np.savez(f'{OUT}/L_v2v_pools.npz', **{f'{k}__{i:03d}': s for k, v in pools.items() for i, s in enumerate(v)})
# exploratory (added after L1, see prereg_L.md): all V2V epochs, true range <= 20 m (keeps timing errors)
Vall = A[(A.kind == 'V2V') & (A.true <= 20)]
pools['allepoch'] = [s for ap in (105, 104) for s in seqs(Vall[Vall.ap == ap])]
np.savez(f'{OUT}/L_v2v_pools.npz', **{f'{k}__{i:03d}': s for k, v in pools.items() for i, s in enumerate(v)})
pool = pools['main']
A[['t', 'ap', 'kind', 'range', 'true', 'rate', 'res']].to_csv(f'{OUT}/L1_residuals.csv', index=False)
json.dump(dict(counts=dict(raw_slots=n_raw, status_ok=n_ok, known_units=n_known, used_all=int(len(A)), used_slow=int(len(R))),
               utm_scale=KUTM, slope_res_on_rate=slope, slope_res_on_rate_abs_lt_1m=slope_robust,
               slow_v2v_share_vehicle1_below_0p3mps=share_stationary,
               pools={k: dict(sequences=len(v), residuals=int(sum(x.size for x in v))) for k, v in pools.items()},
               offsets=offs, chosen_offset=best, truth_check=truth, residuals=summ,
               pool=dict(sequences=len(pool), residuals=int(sum(s.size for s in pool)))),
          open(f'{OUT}/L1_summary.json', 'w'), indent=1)
print(json.dumps(dict(counts=dict(all=int(len(A)), slow=int(len(R))), offsets=offs, chosen=best, kutm=KUTM, slope=slope, truth=truth), indent=1))
for k, s in summ.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in s.items() if a in
              ('n', 'median', 'sd', 'sd_robust', 'abs_p95', 'share_gt_0p5', 'share_gt_1', 'lag1', 'true_range_min', 'true_range_max')})
print({k: (len(v), int(sum(x.size for x in v))) for k, v in pools.items()})
