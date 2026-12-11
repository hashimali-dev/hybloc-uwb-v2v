"""
Reference estimator (gated UKF + loop-free V2V) for UWB localization of vehicles in a GNSS-denied
car park. Reproducible Monte Carlo simulator and estimators.

Written with AI assistance (Claude, Anthropic) for the authors; the authors must run,
check and own this code and every result it produces.

Scenario
  Single-level car park 60 m x 40 m; N_a = 8 UWB anchors on the walls at 2.5 m; tags at
  1.5 m. Ego vehicle on a closed loop at 4 m/s. Up to 6 neighbours, each with its own
  sensors and its own filter (gated UKF on DR + anchors, no V2V, so no rumour loop).
Sensors (10 Hz)
  Wheel odometry: v_m = (1 + s) v + n_v, s = 1 % scale error (estimated as a state).
  Gyro: w_m = w + b_g + n_w (bias estimated).
  UWB DS-TWR anchor ranges: Gaussian noise + time-correlated NLOS bias (per vehicle and
  anchor, two-state Markov chain, mean NLOS dwell 2 s, exponential bias per episode).
  V2V: neighbour beacons (position, heading, speed, 2x2 position covariance) with latency
  and loss; ego measures a UWB range to each neighbour within 20 m.
Estimators (same data in every run)
  DR, LS (Levenberg-Marquardt trilateration), EKF, UKF, MCC-UKF (maximum-correntropy
  update, Chen et al. 2017 / Wang et al. 2017), UKF+G (chi-square gate + re-acquisition),
  CI-plain / CI-accept (UKF+G + V2V ranges fused by covariance intersection, without /
  with the acceptance test that the position-covariance trace must decrease),
  HybLoc (UKF+G local filter, whose estimate is broadcast, plus a cooperative filter that
  fuses neighbours' LOCAL estimates as independent V2V ranges with gate + correction check),
  MCC-UKF+G (stress test only: gate + re-acquisition, then the MCC update on kept ranges),
  HybLoc-2Hz (stress test only: V2V updates every 5th epoch).
The MCC kernel width used in all reported runs is 1.0 (v3_config.json), not the P0 default.
State x = [x, y, psi, b_g, s]; DR is the process-model input.
"""
import numpy as np

DT = 0.1
ANCH = np.array([[0, 0], [20, 0], [40, 0], [60, 0], [60, 40], [40, 40], [20, 40], [0, 40]], float)
DZ2 = (2.5 - 1.5) ** 2
CHI2_1 = 6.635          # chi-square 1 DoF, 99 %
REACQ_N, REACQ_VAR = 10, 4.0
NX = 5

P0 = dict(sig_uwb=0.10, p_nlos=0.15, nlos_mean=0.6, sig_v=0.05, v_scale=0.01, sig_w=0.01,
          gyro_bias=0.005, sig_pv=0.02, sig_pw=0.005, sig_v2v=0.15, v2v_max=20.0, latency=1, loss=0.10, outage=None,
          outage_anchors=None, outage_ego_only=False, n_nb=3, mis=1.0, tau=0.5, mcc_sigma=2.0, ci_strict=False, T=120.0)


# ----------------------------------------------------------------------------- scenario
def loop_xy(s, k=11):
    pts = np.array([[8, 8], [52, 8], [52, 32], [8, 32], [8, 8]], float)
    seg = np.diff(pts, axis=0)
    L = np.r_[0, np.cumsum(np.hypot(*seg.T))]

    def raw(si):
        si = si % L[-1]
        j = np.clip(np.searchsorted(L, si, side="right") - 1, 0, 3)
        return pts[j] + (seg[j] / np.hypot(*seg[j].T)[:, None]) * (si - L[j])[:, None]
    s = np.atleast_1d(np.asarray(s, float))
    return np.mean([raw(s + o) for o in (np.arange(k) - k // 2) * 0.4], axis=0)


def trajectories(T):
    t = np.arange(0, T, DT)
    ego = loop_xy(20.0 + 4.0 * t)
    nbs = [loop_xy(20.0 + 4.0 * t - 8.0),                                       # follower
           np.c_[30 + 14 * np.cos(-0.12 * t), 20 + 8 * np.sin(-0.12 * t)],     # inner lane
           np.tile([30.0, 3.0], (t.size, 1)),                                  # parked
           loop_xy(20.0 + 4.0 * t - 16.0),                                     # 2nd follower
           loop_xy(100.0 - 3.0 * t),                                           # opposite direction
           np.tile([10.0, 36.0], (t.size, 1))]                                 # parked 2
    return t, ego, nbs


def kinematics(xy, rng=None, p=None):
    """Speed and yaw-rate profiles of a nominal path, then the TRUE trajectory obtained by
    integrating the same discrete unicycle model the filters use (so that the process model
    is exact up to the simulated sensor errors)."""
    d = np.gradient(xy, DT, axis=0)
    v = np.hypot(*d.T)
    psi_n = np.unwrap(np.where(v > 1e-6, np.arctan2(d[:, 1], d[:, 0]), 0.0))
    w = np.r_[np.diff(psi_n) / DT, 0.0]
    n = len(v); tr = np.empty((n, 2)); psi = np.empty(n)
    tr[0] = xy[0]; psi[0] = psi_n[0]
    for k in range(1, n):
        if rng is not None:   # small unmodelled motion (slip, steering jitter), in Q as well
            v[k - 1] = max(v[k - 1] + rng.normal(0, p["sig_pv"]), 0.0) if v[k - 1] > 0 else 0.0
            w[k - 1] = w[k - 1] + (rng.normal(0, p["sig_pw"]) if v[k - 1] > 0 else 0.0)
        tr[k] = tr[k - 1] + v[k - 1] * DT * np.array([np.cos(psi[k - 1]), np.sin(psi[k - 1])])
        psi[k] = psi[k - 1] + w[k - 1] * DT
    return tr, psi, v, w


def nlos_chain(rng, n, na, p_nlos, mean):
    """Two-state Markov NLOS bias, mean dwell 2 s, exponential bias per episode (+|N(0,0.05)| jitter)."""
    p_exit = DT / 2.0
    p_enter = p_exit * p_nlos / max(1 - p_nlos, 1e-9)
    state = rng.random(na) < p_nlos
    bias = rng.exponential(mean, na)
    nl = np.zeros((n, na))
    U = rng.random((n, na)); E = rng.exponential(mean, (n, na)); J = np.abs(rng.normal(0, 0.05, (n, na)))
    for k in range(n):
        enter = (~state) & (U[k] < p_enter)
        state = np.where(state, U[k] >= p_exit, enter)
        bias = np.where(enter, E[k], bias)
        nl[k] = state * (bias + J[k])
    return nl


def emp_block_errors(rng, n, na, p_nlos, emp):
    """Test set E: like emp_errors, but each anchor's LOS noise is a contiguous sequence from one
    randomly chosen LOS test file (recorded order kept, wrapping around), and each NLOS episode
    uses a contiguous sequence from one file of a uniformly chosen material. Global LOS median
    removed and LOS noise scaled by 1/sqrt(2) as in test set D; per-file offsets are kept."""
    los_files, nlos_files = emp["los"], emp["nlos"]          # lists of 1-D arrays; nlos: list per material
    p_exit = DT / 2.0
    p_enter = p_exit * p_nlos / max(1 - p_nlos, 1e-9)
    noise = np.empty((n, na))
    for a in range(na):
        s = los_files[rng.integers(len(los_files))]; i0 = rng.integers(len(s))
        noise[:, a] = s[(i0 + np.arange(n)) % len(s)]
    def start_episode():
        mat = nlos_files[rng.integers(len(nlos_files))]
        s = mat[rng.integers(len(mat))]
        return s, int(rng.integers(len(s)))
    state = rng.random(na) < p_nlos
    cur = [start_episode() for _ in range(na)]; pos = np.zeros(na, int)
    nl = np.zeros((n, na)); U = rng.random((n, na))
    for k in range(n):
        enter = (~state) & (U[k] < p_enter)
        state = np.where(state, U[k] >= p_exit, enter)
        for a in np.flatnonzero(enter):
            cur[a] = start_episode(); pos[a] = 0
        for a in np.flatnonzero(state):
            s, i0 = cur[a]; v = s[(i0 + pos[a]) % len(s)]; pos[a] += 1
            nl[k, a] = v if v != 0 else 1e-12
    return nl, noise


def emp_errors(rng, n, na, p_nlos, emp):
    """Markov LOS/NLOS process as in nlos_chain; per-epoch LOS noise resampled from the empirical
    LOS pool, NLOS episode bias resampled from the empirical NLOS pools (material chosen uniformly)."""
    los, pools = emp["los"], emp["nlos"]
    p_exit = DT / 2.0
    p_enter = p_exit * p_nlos / max(1 - p_nlos, 1e-9)
    def draw_bias(k):
        m = rng.integers(len(pools), size=k)
        return np.array([pools[i][rng.integers(len(pools[i]))] for i in m])
    state = rng.random(na) < p_nlos
    bias = draw_bias(na)
    nl = np.zeros((n, na)); U = rng.random((n, na))
    noise = los[rng.integers(len(los), size=(n, na))]
    for k in range(n):
        enter = (~state) & (U[k] < p_enter)
        state = np.where(state, U[k] >= p_exit, enter)
        if enter.any():
            bias = bias.copy(); bias[enter] = draw_bias(int(enter.sum()))
        nl[k] = np.where(state, bias, 0.0) + 0.0 * state
        nl[k][state & (nl[k] == 0)] = 1e-12     # keep the NLOS flag even for a zero bias
    return nl, noise


def sense(rng, t, xy, p):
    xy, psi, v, w = kinematics(xy, rng, p)
    n = t.size
    v_m = v * (1 + p["v_scale"]) + rng.normal(0, p["sig_v"], n)
    w_m = w + p["gyro_bias"] + rng.normal(0, p["sig_w"], n)
    anch_true = p.get("anch_true", ANCH)
    true_r = np.sqrt(((xy[:, None, :] - anch_true[None]) ** 2).sum(-1) + DZ2)
    if p.get("emp_block") is not None:  # test set E: contiguous blocks of measured errors
        nl, los_noise = emp_block_errors(rng, n, len(ANCH), p["p_nlos"], p["emp_block"])
        r = true_r + los_noise + nl
    elif p.get("emp") is not None:        # test set D: empirical LOS noise and NLOS biases (UTIL data)
        nl, los_noise = emp_errors(rng, n, len(ANCH), p["p_nlos"], p["emp"])
        r = true_r + los_noise + nl
    else:
        nl = nlos_chain(rng, n, len(ANCH), p["p_nlos"], p["nlos_mean"])
        r = true_r + rng.normal(0, p["sig_uwb"], true_r.shape) + nl
    avail = np.ones_like(r, bool)
    if p["outage"]:
        a, b = p["outage"]
        idx = slice(None) if p["outage_anchors"] is None else list(p["outage_anchors"])
        rows = (t >= a) & (t < b)
        sub = avail[rows]; sub[:, idx] = False; avail[rows] = sub
    return dict(xy=xy, psi=psi, v_m=v_m, w_m=w_m, r=r, avail=avail, nlos=nl != 0)


# ----------------------------------------------------------------------------- models
def f_proc(X, u):
    """Vectorised over rows of X (sigma points)."""
    v, w = u
    X = np.atleast_2d(X).copy()
    vt = v * (1 - X[:, 4])
    X[:, 0] += vt * np.cos(X[:, 2]) * DT
    X[:, 1] += vt * np.sin(X[:, 2]) * DT
    X[:, 2] += (w - X[:, 3]) * DT
    return X


def Q_mat(x, p):
    G = np.array([[np.cos(x[2]) * DT, 0], [np.sin(x[2]) * DT, 0], [0, DT], [0, 0], [0, 0]])
    Q = G @ np.diag([p["sig_v"] ** 2 + p["sig_pv"] ** 2, p["sig_w"] ** 2 + p["sig_pw"] ** 2]) @ G.T
    Q[3, 3] = 1e-9; Q[4, 4] = 1e-9
    return p["mis"] * (Q + 1e-8 * np.eye(NX))


def ranges(pos, pts, dz2):
    """pos (S,2) x pts (m,2) -> (S,m)."""
    pos = np.atleast_2d(pos)
    return np.sqrt(((pos[:, None, :] - pts[None]) ** 2).sum(-1) + dz2[None])


def ls_fix(r, avail, guess):
    if avail.sum() < 3:
        return None
    p_ = guess.copy(); mu = 1e-2
    pts, z = ANCH[avail], r[avail]; dz = np.full(len(z), DZ2)
    for _ in range(25):
        rh = ranges(p_, pts, dz)[0]; res = rh - z
        J = (p_ - pts) / rh[:, None]
        A = J.T @ J; g = J.T @ res
        step = np.linalg.solve(A + mu * np.diag(np.diag(A)) + 1e-9 * np.eye(2), -g)
        if np.sum((ranges(p_ + step, pts, dz)[0] - z) ** 2) < np.sum(res ** 2):
            p_ = p_ + step; mu *= 0.3
        else:
            mu *= 10
        if np.linalg.norm(step) < 1e-4:
            break
    return p_


def init_state(d, seed):
    rng0 = np.random.default_rng(seed)
    p0 = ls_fix(d["r"][0], d["avail"][0], np.array([30.0, 20.0]))
    if p0 is None:
        p0 = np.array([30.0, 20.0])
    x = np.r_[p0, d["psi"][0] + rng0.normal(0, 0.1), 0.0, 0.0]
    return x, np.diag([0.25, 0.25, 0.01, 1e-4, 0.02 ** 2])


class UT:
    def __init__(self, n=NX, alpha=1.0, beta=2.0, kappa=0.0):
        self.n = n; self.lam = alpha ** 2 * (n + kappa) - n
        self.Wm = np.full(2 * n + 1, 1 / (2 * (n + self.lam))); self.Wc = self.Wm.copy()
        self.Wm[0] = self.lam / (n + self.lam); self.Wc[0] = self.Wm[0] + 1 - alpha ** 2 + beta

    def sigma(self, x, P):
        A = (self.n + self.lam) * psd(P)
        try:
            S = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(A); S = V * np.sqrt(np.maximum(w, 1e-12))
        return np.vstack([x, x + S.T, x - S.T])


def psd(P, floor=1e-10):
    """Symmetrise and, only if needed, clip eigenvalues (numerical safeguard)."""
    P = 0.5 * (P + P.T)
    w = np.linalg.eigvalsh(P)
    if w[0] < floor:
        w, V = np.linalg.eigh(P)
        P = (V * np.maximum(w, floor)) @ V.T
    return P


UTr = UT()


def ut_update(x, P, z, pts, dz, Rdiag, keep=None):
    """UKF update with range measurements; returns x, P, innovation stats."""
    X = UTr.sigma(x, P)
    Z = ranges(X[:, :2], pts, dz)
    zh = UTr.Wm @ Z; dZ = Z - zh
    S = (UTr.Wc[:, None] * dZ).T @ dZ + np.diag(Rdiag)
    C = (UTr.Wc[:, None] * (X - x)).T @ dZ
    K = C @ np.linalg.pinv(S)
    xn = x + K @ (z - zh)
    Pn = P - K @ S @ K.T
    if not (np.all(np.isfinite(xn)) and np.all(np.isfinite(Pn))):
        return x, P            # numerical guard: skip a non-finite update
    return xn, psd(Pn)


def innov(x, P, z, pts, dz, Rdiag):
    X = UTr.sigma(x, P)
    Z = ranges(X[:, :2], pts, dz)
    zh = UTr.Wm @ Z; dZ = Z - zh
    S = (UTr.Wc[:, None] * dZ).T @ dZ + np.diag(Rdiag)
    out = (z - zh) ** 2 / np.maximum(np.diag(S), 1e-12)
    return np.where(np.isfinite(out), out, np.inf)


MCC_LAST = {"wmax": 1.0, "fallbacks": 0}


def mcc_update(x, P, z, pts, dz, Rdiag, sigma, iters=5, eps=1e-6, swhiten=False):
    """Maximum-correntropy UKF update (fixed-point; Chen et al. 2017 MCKF with the UKF's
    statistical linearisation, as in Wang et al. 2017). With swhiten=True (protocol G), the
    kernel weights of the range residuals are computed on residuals whitened by the innovation
    standard deviation sqrt(diag(H P H^T + R)) instead of sqrt(R). The largest final range
    weight is stored in MCC_LAST['wmax'] for the fallback safeguard."""
    X = UTr.sigma(x, P)
    Z = ranges(X[:, :2], pts, dz)
    zh = UTr.Wm @ Z; dZ = Z - zh
    Pxz = (UTr.Wc[:, None] * (X - x)).T @ dZ
    H = np.linalg.solve(P, Pxz).T                     # statistical linearisation
    R = np.diag(Rdiag)
    Bp = np.linalg.cholesky(psd(P, 1e-12) + 1e-12 * np.eye(NX)); Br = np.diag(np.sqrt(Rdiag))
    Bpi = np.linalg.inv(Bp); Bri = np.diag(1 / np.sqrt(Rdiag))
    y = z - zh + H @ x                                 # linearised measurement
    Bwi = np.diag(1 / np.sqrt(np.diag(H @ P @ H.T) + Rdiag)) if swhiten else Bri
    D = np.r_[Bpi @ x, Bwi @ y]; Wm_ = np.vstack([Bpi, Bwi @ H])
    xt = x.copy()
    for _ in range(iters):
        e = D - Wm_ @ xt
        g = np.exp(-e ** 2 / (2 * sigma ** 2)); g = np.maximum(g, 1e-8)
        Cx, Cy = g[:NX], g[NX:]
        Pt = Bp @ np.diag(1 / Cx) @ Bp.T
        Rt = Br @ np.diag(1 / Cy) @ Br.T
        K = Pt @ H.T @ np.linalg.pinv(H @ Pt @ H.T + Rt)
        xn = x + K @ (z - zh)
        if np.linalg.norm(xn - xt) / max(np.linalg.norm(xt), 1e-9) <= eps:
            xt = xn; break
        xt = xn
    MCC_LAST["wmax"] = float(Cy.max())
    I_KH = np.eye(NX) - K @ H
    Pn = I_KH @ P @ I_KH.T + K @ R @ K.T
    return xt, psd(Pn)


def huber_update(x, P, z, pts, dz, Rdiag, c=1.345, iters=5, eps=1e-6):
    """Huber-based UKF update (Karlgaard and Schaub's Huber filter with the UKF's statistical
    linearisation): iteratively re-weighted least squares on the stacked, whitened prior and
    measurement residuals, with the standard Huber constant c = 1.345 (not tuned)."""
    X = UTr.sigma(x, P)
    Z = ranges(X[:, :2], pts, dz)
    zh = UTr.Wm @ Z; dZ = Z - zh
    Pxz = (UTr.Wc[:, None] * (X - x)).T @ dZ
    H = np.linalg.solve(P, Pxz).T
    R = np.diag(Rdiag)
    Bp = np.linalg.cholesky(psd(P, 1e-12) + 1e-12 * np.eye(NX)); Br = np.diag(np.sqrt(Rdiag))
    Bpi = np.linalg.inv(Bp); Bri = np.diag(1 / np.sqrt(Rdiag))
    y = z - zh + H @ x
    D = np.r_[Bpi @ x, Bri @ y]; Wm_ = np.vstack([Bpi, Bri @ H])
    xt = x.copy(); K = P @ H.T @ np.linalg.pinv(H @ P @ H.T + R)
    for _ in range(iters):
        e = np.abs(D - Wm_ @ xt)
        g = np.where(e <= c, 1.0, c / np.maximum(e, 1e-12))
        Cx, Cy = g[:NX], g[NX:]
        Pt = Bp @ np.diag(1 / Cx) @ Bp.T
        Rt = Br @ np.diag(1 / Cy) @ Br.T
        K = Pt @ H.T @ np.linalg.pinv(H @ Pt @ H.T + Rt)
        xn = x + K @ (z - zh)
        if np.linalg.norm(xn - xt) / max(np.linalg.norm(xt), 1e-9) <= eps:
            xt = xn; break
        xt = xn
    I_KH = np.eye(NX) - K @ H
    Pn = I_KH @ P @ I_KH.T + K @ R @ K.T
    return xt, psd(Pn)


CHI2_2 = 9.21          # chi-square 2 DoF, 99 %


def small_correction(x_old, x_new, P_prior):
    """V2V sanity check: the position correction must lie inside the 99 % ellipse of the prior."""
    d = x_new[:2] - x_old[:2]
    return d @ np.linalg.pinv(P_prior[:2, :2]) @ d <= CHI2_2


def v2v_beacons(nbr, k, p):
    """Usable beacons at epoch k: extrapolated neighbour positions, their covariance and ranges."""
    if nbr is None or k - p["latency"] < 0:
        return []
    kb = k - p["latency"]; lag = p["latency"] * DT
    out = []
    for j in range(nbr["n"]):
        if not nbr["ok"][k, j] or not nbr["beacon"][kb, j]:
            continue
        e = nbr["est"][kb, j]
        pj = e[:2] + e[3] * lag * np.array([np.cos(e[2]), np.sin(e[2])])
        Sj = nbr["cov"][kb, j] + (0.05 * e[3] * lag) ** 2 * np.eye(2)
        out.append((pj, Sj, nbr["rho"][k, j]))
    return out


# ----------------------------------------------------------------------------- filters
def run_filter(d, p, kind="UKF", nbr=None, v2v=None, seed=0, nees=None):
    """kind: EKF | UKF | MCC | UKFG ; v2v: None | 'naive' | 'ci' | 'ci_sel'."""
    x, P = init_state(d, seed)
    N = d["v_m"].size
    out = np.empty((N, 2)); cov = np.empty((N, 2, 2)); head = np.empty(N)
    out[0], cov[0], head[0] = x[:2], P[:2, :2], x[2]
    rej = 0; ruw = p["sig_uwb"] ** 2 + 0.05 ** 2
    MCC_LAST["fallbacks"] = 0
    for k in range(1, N):
        u = (d["v_m"][k - 1], d["w_m"][k - 1])
        if kind == "EKF":
            v = u[0] * (1 - x[4])
            F = np.eye(NX)
            F[0, 2] = -v * np.sin(x[2]) * DT; F[1, 2] = v * np.cos(x[2]) * DT
            F[0, 4] = -u[0] * np.cos(x[2]) * DT; F[1, 4] = -u[0] * np.sin(x[2]) * DT; F[2, 3] = -DT
            x = f_proc(x, u)[0]; P = F @ P @ F.T + Q_mat(x, p)
        else:
            Xp = f_proc(UTr.sigma(x, P), u)
            x = UTr.Wm @ Xp; dX = Xp - x
            P = (UTr.Wc[:, None] * dX).T @ dX + Q_mat(x, p)
        m = d["avail"][k]
        if m.any():
            pts = ANCH[m]; z = d["r"][k, m]; dz = np.full(m.sum(), DZ2); Rd = np.full(m.sum(), p["mis"] * ruw)
            if kind == "EKF":
                zh = ranges(x[:2], pts, dz)[0]
                H = np.zeros((len(z), NX)); H[:, :2] = (x[:2] - pts) / zh[:, None]
                S = H @ P @ H.T + np.diag(Rd); K = P @ H.T @ np.linalg.pinv(S)
                x = x + K @ (z - zh); IKH = np.eye(NX) - K @ H; P = psd(IKH @ P @ IKH.T + K @ np.diag(Rd) @ K.T)
            elif kind == "MCC":
                x, P = mcc_update(x, P, z, pts, dz, Rd, p["mcc_sigma"])
            elif kind == "HUBER":
                x, P = huber_update(x, P, z, pts, dz, Rd)
            elif kind in ("MCCS", "MCCF", "MCCSF"):   # protocol G candidates
                x0, P0_ = x.copy(), P.copy()
                x, P = mcc_update(x, P, z, pts, dz, Rd, p["mcc_sigma"], swhiten=(kind != "MCCF"))
                if kind != "MCCS":            # fallback safeguard
                    if MCC_LAST["wmax"] < p.get("fb_wmin", 0.1):
                        rej += 1
                        if rej >= REACQ_N:    # MCC has rejected every range for N_r epochs
                            P0_[:2, :2] += REACQ_VAR * np.eye(2)
                            x, P = ut_update(x0, P0_, z, pts, dz, Rd); rej = 0
                            MCC_LAST["fallbacks"] += 1
                    else:
                        rej = 0
            elif kind == "MCCG":  # gate + re-acquisition, then MCC on the kept ranges
                keep = innov(x, P, z, pts, dz, Rd) < CHI2_1
                if not keep.any():
                    rej += 1
                    if rej >= REACQ_N:
                        P[:2, :2] += REACQ_VAR * np.eye(2); rej = 0; keep[:] = True
                else:
                    rej = 0
                if keep.any():
                    x, P = mcc_update(x, P, z[keep], pts[keep], dz[keep], Rd[keep], p["mcc_sigma"])
            elif kind == "UKF":
                x, P = ut_update(x, P, z, pts, dz, Rd)
            else:  # UKFG: gate + re-acquisition
                nis = innov(x, P, z, pts, dz, Rd)
                keep = nis < CHI2_1
                if not keep.any():
                    rej += 1
                    if rej >= p.get("reacq_n", REACQ_N):
                        P[:2, :2] += REACQ_VAR * np.eye(2); rej = 0
                        keep[:] = True
                else:
                    rej = 0
                if keep.any():
                    x, P = ut_update(x, P, z[keep], pts[keep], dz[keep], Rd[keep])
        # ---- V2V update (sequential, after anchors)
        if v2v is not None and k % p.get("v2v_every", 1) == 0:
            for pj, Sj, rho in v2v_beacons(nbr, k, p):
                if v2v == "ci_sel" and np.trace(Sj) > p["tau"]:
                    continue
                los = x[:2] - pj; los /= max(np.linalg.norm(los), 1e-6)
                if v2v == "naive":
                    Rj = p["mis"] * p["sig_v2v"] ** 2 + los @ Sj @ los
                    if innov(x, P, np.array([rho]), pj[None], np.zeros(1), np.array([Rj]))[0] < CHI2_1:
                        xn, Pn = ut_update(x, P, np.array([rho]), pj[None], np.zeros(1), np.array([Rj]))
                        if not p.get("corr_check", True) or small_correction(x, xn, P):
                            x, P = xn, Pn
                else:
                    # covariance intersection between ego prior and neighbour: unknown
                    # cross-correlation -> joint bound diag(P/w, Sj/(1-w)); w minimises
                    # the trace of the posterior position covariance.
                    best = None
                    for w in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
                        Pw = P / w
                        Rj = p["mis"] * p["sig_v2v"] ** 2 + los @ Sj @ los / (1 - w)
                        if innov(x, Pw, np.array([rho]), pj[None], np.zeros(1), np.array([Rj]))[0] >= CHI2_1:
                            continue
                        xn, Pn = ut_update(x, Pw, np.array([rho]), pj[None], np.zeros(1), np.array([Rj]))
                        if p.get("corr_check", True) and not small_correction(x, xn, P):
                            continue
                        tr = np.trace(Pn[:2, :2])
                        if best is None or tr < best[0]:
                            best = (tr, xn, Pn)
                    if best is not None and (not p.get("ci_strict", False) or best[0] < np.trace(P[:2, :2])):
                        x, P = best[1], best[2]
        out[k] = x[:2]; cov[k] = P[:2, :2]; head[k] = x[2]
    return out, cov, head


def run_dr(d, seed=0):
    x, _ = init_state(d, seed)
    N = d["v_m"].size; out = np.empty((N, 2)); out[0] = x[:2]
    for k in range(1, N):
        x = f_proc(x, (d["v_m"][k - 1], d["w_m"][k - 1]))[0]; out[k] = x[:2]
    return out


def run_ls(d):
    N = d["v_m"].size; out = np.empty((N, 2)); prev = np.array([30.0, 20.0])
    for k in range(N):
        f = ls_fix(d["r"][k], d["avail"][k], prev)
        if f is not None:
            prev = f
        out[k] = prev
    return out


# ----------------------------------------------------------------------------- experiment
ALL = ["DR", "LS", "EKF", "UKF", "MCC-UKF", "UKF+G", "CI-plain", "CI-accept", "HybLoc"]


def v2v_pool_errors(rng, n, nb, seqs, mode="block", hold=10):
    """Protocol L: V2V range errors drawn from real residual sequences (list of 1-D arrays, 1 Hz).
    block: per neighbor a random sequence and start, each residual held for `hold` epochs (1 s at 10 Hz),
    wrapping around; iid: independent draws from all residuals."""
    out = np.empty((n, nb))
    if mode == "iid":
        allr = np.concatenate(seqs)
        return allr[rng.integers(0, allr.size, (n, nb))]
    need = -(-n // hold)
    for j in range(nb):
        s = seqs[rng.integers(len(seqs))]
        idx = (rng.integers(s.size) + np.arange(need)) % s.size
        out[:, j] = np.repeat(s[idx], hold)[:n]
    return out


def simulate(rng, p):
    t, ego_xy, nb_xy = trajectories(p["T"])
    nb_xy = nb_xy[:p["n_nb"]]
    if p.get("anchor_err", 0) > 0:     # survey error shared by all vehicles (filters use ANCH)
        p = dict(p, anch_true=ANCH + rng.normal(0, p["anchor_err"], ANCH.shape))
    ego = sense(rng, t, ego_xy, p)
    pn = dict(p, outage=None) if p.get("outage_ego_only") else p
    nbs = [sense(rng, t, xy, pn) for xy in nb_xy]
    n = len(nbs)
    est = np.zeros((t.size, n, 4)); cov = np.zeros((t.size, n, 2, 2))
    for j, d in enumerate(nbs):
        pos, c, h = run_filter(d, p, p.get("nb_kind", "UKFG"), seed=100 + j)
        est[:, j, :2] = pos; est[:, j, 2] = h; est[:, j, 3] = d["v_m"]; cov[:, j] = c
    if n:
        true_rho = np.stack([np.hypot(*(ego["xy"] - d["xy"]).T) for d in nbs], 1)
    else:
        true_rho = np.zeros((t.size, 0))
    if p.get("v2v_pool") is not None and n:          # protocol L: real V2V residuals (LUCOOP)
        rho = true_rho + v2v_pool_errors(rng, t.size, n, p["v2v_pool"], p.get("v2v_pool_mode", "block"))
    else:
        rho = true_rho + rng.normal(0, p["sig_v2v"], true_rho.shape)
    if p.get("v2v_nlos", 0) > 0 and n:
        rho = rho + nlos_chain(rng, t.size, n, p["v2v_nlos"], p["nlos_mean"])
    bern = rng.random(true_rho.shape) >= p["loss"]
    if p.get("v2v_offsets") is not None and n:      # protocol L, post hoc S1: constant offset per link (drawn last)
        rho = rho + np.asarray(p["v2v_offsets"])[rng.integers(0, len(p["v2v_offsets"]), n)][None, :]
    nbr = dict(n=n, est=est, cov=cov, rho=rho, nb_err=est[:, :, :2] - np.stack([d["xy"] for d in nbs], 1) if n else None,
               ok=true_rho < p["v2v_max"], beacon=bern)
    return dict(t=t, ego=ego, nbr=nbr, nbs=nbs)


def run_methods(sim, p, methods=ALL):
    d, nbr = sim["ego"], sim["nbr"]
    res = {}
    for m in methods:
        if m == "DR": pos, cov = run_dr(d), None
        elif m == "LS": pos, cov = run_ls(d), None
        elif m == "EKF": pos, cov, _ = run_filter(d, p, "EKF")
        elif m == "UKF": pos, cov, _ = run_filter(d, p, "UKF")
        elif m == "MCC-UKF": pos, cov, _ = run_filter(d, p, "MCC")
        elif m == "UKF+G": pos, cov, _ = run_filter(d, p, "UKFG")
        elif m == "HybLoc": pos, cov, _ = run_filter(d, p, "UKFG", nbr, "naive")
        elif m == "HybLoc-2Hz": pos, cov, _ = run_filter(d, dict(p, v2v_every=5), "UKFG", nbr, "naive")
        elif m == "MCC-UKF+G": pos, cov, _ = run_filter(d, p, "MCCG")
        elif m == "Huber-UKF": pos, cov, _ = run_filter(d, p, "HUBER")
        elif m == "MCC-HybLoc": pos, cov, _ = run_filter(d, p, "MCC", nbr, "naive")
        elif m in ("MCC-S", "MCC-F", "MCC-SF"): pos, cov, _ = run_filter(d, p, {"MCC-S": "MCCS", "MCC-F": "MCCF", "MCC-SF": "MCCSF"}[m])
        elif m in ("MCC-S-HybLoc", "MCC-F-HybLoc", "MCC-SF-HybLoc"):
            pos, cov, _ = run_filter(d, p, {"MCC-S-HybLoc": "MCCS", "MCC-F-HybLoc": "MCCF", "MCC-SF-HybLoc": "MCCSF"}[m], nbr, "naive")
        elif m == "UKF+G-noR": pos, cov, _ = run_filter(d, dict(p, reacq_n=10**9), "UKFG")
        elif m == "HybLoc-noC": pos, cov, _ = run_filter(d, dict(p, corr_check=False), "UKFG", nbr, "naive")
        elif m == "CI-plain": pos, cov, _ = run_filter(d, dict(p, ci_strict=False), "UKFG", nbr, "ci")
        elif m == "CI-accept": pos, cov, _ = run_filter(d, dict(p, ci_strict=True), "UKFG", nbr, "ci")
        e = pos - d["xy"]
        err = np.hypot(*e.T)
        nees = None
        if cov is not None:
            nees = np.einsum('ki,kij,kj->k', e, np.linalg.inv(cov + 1e-12 * np.eye(2)), e)
        res[m] = (err, nees)
    return res


def metrics(err, nees):
    out = dict(rmse=float(np.sqrt(np.mean(err ** 2))), median=float(np.median(err)),
               p95=float(np.percentile(err, 95)), max=float(err.max()))
    out["anees"] = float(np.mean(nees)) if nees is not None else np.nan
    return out


# ----------------------------------------------------------------------------- full network
def simulate_network(rng, p, mode):
    """All vehicles (ego + n_nb neighbours) run UKF+G and, if mode != 'none', fuse V2V ranges
    from each other's beacons ('naive' or 'ci'), so information can circulate (loops).
    Returns per-vehicle errors and NEES (vehicle 0 = ego)."""
    t, ego_xy, nb_xy = trajectories(p["T"])
    paths = [ego_xy] + nb_xy[:p["n_nb"]]
    V = len(paths)
    data = []
    for i, xy in enumerate(paths):
        pi = p if (i == 0 or not p.get("outage_ego_only")) else dict(p, outage=None)
        data.append(sense(rng, t, xy, pi))
    N = t.size
    true = np.stack([d["xy"] for d in data], 1)                       # (N, V, 2)
    D = np.linalg.norm(true[:, :, None] - true[:, None, :], axis=-1)  # (N, V, V)
    rho = D + rng.normal(0, p["sig_v2v"], D.shape); rho = 0.5 * (rho + rho.transpose(0, 2, 1))
    ok = (D < p["v2v_max"]) & ~np.eye(V, dtype=bool)[None]
    beacon = rng.random((N, V)) >= p["loss"]
    X = []; Pm = []; rej = np.zeros(V, int)
    for i, d in enumerate(data):
        x, P = init_state(d, 100 + i); X.append(x); Pm.append(P)
    hist_x = np.zeros((N, V, NX)); hist_P = np.zeros((N, V, 2, 2)); hist_v = np.zeros((N, V))
    for i in range(V):
        hist_x[0, i] = X[i]; hist_P[0, i] = Pm[i][:2, :2]
    ruw = p["sig_uwb"] ** 2 + 0.05 ** 2; lag = p["latency"]
    for k in range(1, N):
        for i, d in enumerate(data):
            x, P = X[i], Pm[i]
            u = (d["v_m"][k - 1], d["w_m"][k - 1])
            Xp = f_proc(UTr.sigma(x, P), u); x = UTr.Wm @ Xp; dX = Xp - x
            P = (UTr.Wc[:, None] * dX).T @ dX + Q_mat(x, p)
            m = d["avail"][k]
            if m.any():
                pts = ANCH[m]; z = d["r"][k, m]; dz = np.full(m.sum(), DZ2); Rd = np.full(m.sum(), ruw)
                keep = innov(x, P, z, pts, dz, Rd) < CHI2_1
                if not keep.any():
                    rej[i] += 1
                    if rej[i] >= REACQ_N:
                        P[:2, :2] += REACQ_VAR * np.eye(2); rej[i] = 0; keep[:] = True
                else:
                    rej[i] = 0
                if keep.any():
                    x, P = ut_update(x, P, z[keep], pts[keep], dz[keep], Rd[keep])
            X[i], Pm[i] = x, P
        if mode in ("naive", "ci") and k - lag >= 0:
            kb = k - lag
            for i in range(V):
                x, P = X[i], Pm[i]
                for j in range(V):
                    if not ok[k, i, j] or not beacon[kb, j]:
                        continue
                    e = hist_x[kb, j]; vj = hist_v[kb, j]
                    pj = e[:2] + vj * lag * DT * np.array([np.cos(e[2]), np.sin(e[2])])
                    Sj = hist_P[kb, j] + (0.05 * vj * lag * DT) ** 2 * np.eye(2)
                    los = x[:2] - pj; los /= max(np.linalg.norm(los), 1e-6)
                    zz = np.array([rho[k, i, j]])
                    if mode == "naive":
                        Rj = p["sig_v2v"] ** 2 + los @ Sj @ los
                        if innov(x, P, zz, pj[None], np.zeros(1), np.array([Rj]))[0] < CHI2_1:
                            xn, Pn = ut_update(x, P, zz, pj[None], np.zeros(1), np.array([Rj]))
                            if small_correction(x, xn, P):
                                x, P = xn, Pn
                    else:
                        best = None
                        for w in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95):
                            Pw = P / w; Rj = p["sig_v2v"] ** 2 + los @ Sj @ los / (1 - w)
                            if innov(x, Pw, zz, pj[None], np.zeros(1), np.array([Rj]))[0] >= CHI2_1:
                                continue
                            xn, Pn = ut_update(x, Pw, zz, pj[None], np.zeros(1), np.array([Rj]))
                            if not small_correction(x, xn, P):
                                continue
                            tr = np.trace(Pn[:2, :2])
                            if best is None or tr < best[0]:
                                best = (tr, xn, Pn)
                        if best is not None and best[0] < np.trace(P[:2, :2]):
                            x, P = best[1], best[2]
                X[i], Pm[i] = x, P
        for i in range(V):
            hist_x[k, i] = X[i]; hist_P[k, i] = Pm[i][:2, :2]; hist_v[k, i] = data[i]["v_m"][k] * (1 - X[i][4])
    if mode == "hybloc":
        # loop-free design: every vehicle broadcasts its LOCAL estimate (DR + anchors, the
        # pass above with mode 'none'); its cooperative filter fuses the neighbours' local
        # estimates as independent V2V measurements (with gate and correction check).
        for i in range(V):
            others = [j for j in range(V) if j != i]
            est = np.zeros((N, len(others), 4)); cov = np.zeros((N, len(others), 2, 2))
            for c, j in enumerate(others):
                est[:, c, :3] = hist_x[:, j, :3]; est[:, c, 3] = hist_v[:, j]; cov[:, c] = hist_P[:, j]
            nbr = dict(n=len(others), est=est, cov=cov, rho=rho[:, i, others], ok=ok[:, i, others],
                       beacon=beacon[:, others])
            pos, c2, h2 = run_filter(data[i], p, "UKFG", nbr, "naive", seed=100 + i)
            coop_x = pos if i == 0 else coop_x
            if i == 0:
                out_x = np.zeros((N, V, 2)); out_P = np.zeros((N, V, 2, 2))
            out_x[:, i] = pos; out_P[:, i] = c2
        e = out_x - true
    else:
        e = hist_x[:, :, :2] - true
        out_P = hist_P
    err = np.linalg.norm(e, axis=-1)
    nees = np.einsum('kvi,kvij,kvj->kv', e, np.linalg.inv(out_P + 1e-12 * np.eye(2)), e)
    return err, nees
