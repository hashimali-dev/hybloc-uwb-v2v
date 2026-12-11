"""Post hoc additions (see prereg_D.md): centralized joint UKF benchmark and posterior CRLB.
Imports the simulator and estimators of hybloc_v3.py unchanged."""
import numpy as np
import hybloc_v3 as H

NX = H.NX


# ----------------------------------------------------------------------------- centralized filter
def network_data(rng, p):
    """Generate exactly the same data as hybloc_v3.simulate_network for the same rng state."""
    t, ego_xy, nb_xy = H.trajectories(p["T"])
    paths = [ego_xy] + nb_xy[:p["n_nb"]]
    data = []
    for i, xy in enumerate(paths):
        pi = p if (i == 0 or not p.get("outage_ego_only")) else dict(p, outage=None)
        data.append(H.sense(rng, t, xy, pi))
    true = np.stack([d["xy"] for d in data], 1)
    D = np.linalg.norm(true[:, :, None] - true[:, None, :], axis=-1)
    rho = D + rng.normal(0, p["sig_v2v"], D.shape); rho = 0.5 * (rho + rho.transpose(0, 2, 1))
    ok = (D < p["v2v_max"]) & ~np.eye(len(paths), dtype=bool)[None]
    beacon = rng.random((t.size, len(paths))) >= p["loss"]     # same draw as simulate_network
    return t, data, true, rho, ok, beacon


class UTn(H.UT):
    pass


def run_central(rng, p, matched=False):
    """One UKF over the stacked states of all vehicles; anchor ranges per vehicle with the same
    gate and re-acquisition rule; each V2V pair once per epoch with variance sig_v2v^2 / 2."""
    t, data, true, rho, ok, beacon = network_data(rng, p)
    lag = p["latency"]
    V = len(data); n = NX * V; N = t.size
    ut = UTn(n=n)
    x = np.zeros(n); P = np.zeros((n, n))
    for i, d in enumerate(data):
        xi, Pi = H.init_state(d, 100 + i)
        x[NX * i:NX * (i + 1)] = xi; P[NX * i:NX * (i + 1), NX * i:NX * (i + 1)] = Pi
    ruw = p["sig_uwb"] ** 2 + 0.05 ** 2; rv = p["sig_v2v"] ** 2 / 2
    rej = np.zeros(V, int)
    est = np.zeros((N, V, 2)); cov = np.zeros((N, V, 2, 2))
    for i in range(V):
        est[0, i] = x[NX * i:NX * i + 2]; cov[0, i] = P[NX * i:NX * i + 2, NX * i:NX * i + 2]

    def update(x, P, h, z, R):
        X = ut.sigma(x, P); Z = h(X)
        zh = ut.Wm @ Z; dZ = Z - zh
        S = (ut.Wc[:, None] * dZ).T @ dZ + np.diag(R)
        C = (ut.Wc[:, None] * (X - x)).T @ dZ
        K = C @ np.linalg.pinv(S)
        xn = x + K @ (z - zh); Pn = P - K @ S @ K.T
        if not (np.all(np.isfinite(xn)) and np.all(np.isfinite(Pn))):
            return x, P
        return xn, H.psd(Pn)

    def nis(x, P, h, z, R):
        X = ut.sigma(x, P); Z = h(X)
        zh = ut.Wm @ Z; dZ = Z - zh
        s = (ut.Wc[:, None] * dZ ** 2).sum(0) + R
        return (z - zh) ** 2 / s

    for k in range(1, N):
        # prediction, vehicle by vehicle on the joint sigma points
        X = ut.sigma(x, P)
        for i, d in enumerate(data):
            sl = slice(NX * i, NX * (i + 1))
            X[:, sl] = H.f_proc(X[:, sl], (d["v_m"][k - 1], d["w_m"][k - 1]))
        x = ut.Wm @ X; dX = X - x
        P = (ut.Wc[:, None] * dX).T @ dX
        for i in range(V):
            sl = slice(NX * i, NX * (i + 1)); P[sl, sl] += H.Q_mat(x[sl], p)
        # anchor updates, per vehicle
        for i, d in enumerate(data):
            m = d["avail"][k]
            if not m.any():
                continue
            pts = H.ANCH[m]; z = d["r"][k, m]; R = np.full(m.sum(), ruw)
            h = lambda Xs, i=i, pts=pts: H.ranges(Xs[:, NX * i:NX * i + 2], pts, np.full(len(pts), H.DZ2))
            keep = nis(x, P, h, z, R) < H.CHI2_1
            if not keep.any():
                rej[i] += 1
                if rej[i] >= H.REACQ_N:
                    P[NX * i:NX * i + 2, NX * i:NX * i + 2] += H.REACQ_VAR * np.eye(2); rej[i] = 0; keep[:] = True
            else:
                rej[i] = 0
            if keep.any():
                pk = pts[keep]
                hk = lambda Xs, i=i, pk=pk: H.ranges(Xs[:, NX * i:NX * i + 2], pk, np.full(len(pk), H.DZ2))
                x, P = update(x, P, hk, z[keep], R[keep])
        # V2V ranges, each pair once
        for i in range(V):
            for j in range(i + 1, V):
                if not ok[k, i, j]:
                    continue
                if matched and (k - lag < 0 or not (beacon[k - lag, i] or beacon[k - lag, j])):
                    continue          # matched information: the pair is usable only if a beacon got through
                h = lambda Xs, i=i, j=j: np.linalg.norm(Xs[:, NX * i:NX * i + 2] - Xs[:, NX * j:NX * j + 2], axis=1)[:, None]
                z = np.array([rho[k, i, j]]); R = np.array([rv])
                if nis(x, P, h, z, R)[0] < H.CHI2_1:
                    x, P = update(x, P, h, z, R)
        for i in range(V):
            est[k, i] = x[NX * i:NX * i + 2]; cov[k, i] = P[NX * i:NX * i + 2, NX * i:NX * i + 2]
    e = est - true
    err = np.linalg.norm(e, axis=-1)
    nees = np.einsum('kvi,kvij,kvj->kv', e, np.linalg.inv(cov + 1e-12 * np.eye(2)), e)
    return err, nees


# ----------------------------------------------------------------------------- posterior CRLB
def pcrlb(d, p, los_only=False):
    """Recursive Cramer-Rao bound (Tichavsky et al. 1998), covariance form, evaluated along the
    true trajectory of one run for the ego vehicle without V2V. Process noise = true odometry
    noise only (sig_v, sig_w); gyro bias and scale factor are constant states.
    Returns sqrt(trace) of the position block of the bound at every epoch."""
    N = d["v_m"].size
    s_true = 1 - 1 / (1 + p["v_scale"])                 # scale state such that v = v_m (1 - s)
    _, Pb = H.init_state(d, 0)
    Pb = Pb.copy()
    out = np.empty(N); out[0] = np.sqrt(Pb[0, 0] + Pb[1, 1])
    for k in range(1, N):
        psi = d["psi"][k - 1]; vm = d["v_m"][k - 1]
        v = vm * (1 - s_true)
        F = np.eye(NX)
        F[0, 2] = -v * np.sin(psi) * H.DT; F[1, 2] = v * np.cos(psi) * H.DT
        F[0, 4] = -vm * np.cos(psi) * H.DT; F[1, 4] = -vm * np.sin(psi) * H.DT; F[2, 3] = -H.DT
        G = np.array([[np.cos(psi) * H.DT * (1 - s_true), 0], [np.sin(psi) * H.DT * (1 - s_true), 0],
                      [0, H.DT], [0, 0], [0, 0]])
        Q = G @ np.diag([p["sig_v"] ** 2, p["sig_w"] ** 2]) @ G.T
        Pp = F @ Pb @ F.T + Q
        m = d["avail"][k].copy()
        if los_only:
            m &= ~d["nlos"][k]
        if m.any():
            pts = H.ANCH[m]; pos = d["xy"][k]
            r = H.ranges(pos, pts, np.full(len(pts), H.DZ2))[0]
            Hm = np.zeros((len(pts), NX)); Hm[:, :2] = (pos - pts) / r[:, None]
            Jm = Hm.T @ Hm / p["sig_uwb"] ** 2
            Pb = np.linalg.inv(np.linalg.inv(Pp) + Jm)
        else:
            Pb = Pp
        Pb = 0.5 * (Pb + Pb.T)
        out[k] = np.sqrt(Pb[0, 0] + Pb[1, 1])
    return out


# ----------------------------------------------------------------------------- network PCRLB (protocol G3)
def pcrlb_network(rng, p, los_only=True, v2v=True):
    """Recursive PCRLB of the stacked state of all vehicles (same data as simulate_network for the
    same rng state), with the true odometry noise, all LOS anchor ranges and every V2V pair within
    v2v_max (variance sig_v2v^2/2, each pair once). Returns the trace of the ego position block (m^2) at every epoch."""
    t, data, true, rho, ok, beacon = network_data(rng, p)
    V = len(data); n = NX * V; N = t.size
    s_true = 1 - 1 / (1 + p["v_scale"])
    Pb = np.zeros((n, n))
    for i, d in enumerate(data):
        _, Pi = H.init_state(d, 100 + i); Pb[NX * i:NX * (i + 1), NX * i:NX * (i + 1)] = Pi
    out = np.empty(N); out[0] = Pb[0, 0] + Pb[1, 1]
    for k in range(1, N):
        F = np.eye(n); Q = np.zeros((n, n))
        for i, d in enumerate(data):
            psi = d["psi"][k - 1]; vm = d["v_m"][k - 1]; v = vm * (1 - s_true); o = NX * i
            F[o, o + 2] = -v * np.sin(psi) * H.DT; F[o + 1, o + 2] = v * np.cos(psi) * H.DT
            F[o, o + 4] = -vm * np.cos(psi) * H.DT; F[o + 1, o + 4] = -vm * np.sin(psi) * H.DT; F[o + 2, o + 3] = -H.DT
            G = np.array([[np.cos(psi) * H.DT * (1 - s_true), 0], [np.sin(psi) * H.DT * (1 - s_true), 0],
                          [0, H.DT], [0, 0], [0, 0]])
            Q[o:o + NX, o:o + NX] = G @ np.diag([p["sig_v"] ** 2, p["sig_w"] ** 2]) @ G.T
        Pp = F @ Pb @ F.T + Q
        rows = []; w = []
        for i, d in enumerate(data):
            m = d["avail"][k] & ~d["nlos"][k] if los_only else d["avail"][k].copy()
            if m.any():
                pts = H.ANCH[m]; pos = d["xy"][k]
                r = H.ranges(pos, pts, np.full(len(pts), H.DZ2))[0]
                Hm = np.zeros((len(pts), n)); Hm[:, NX * i:NX * i + 2] = (pos - pts) / r[:, None]
                rows.append(Hm); w += [1 / p["sig_uwb"] ** 2] * len(pts)
        for i in range(V):
            for j in range(i + 1, V):
                if v2v and ok[k, i, j]:
                    u = true[k, i] - true[k, j]; u = u / np.linalg.norm(u)
                    h = np.zeros((1, n)); h[0, NX * i:NX * i + 2] = u; h[0, NX * j:NX * j + 2] = -u
                    rows.append(h); w.append(2 / p["sig_v2v"] ** 2)
        if rows:
            Hm = np.vstack(rows); J = Hm.T @ (np.array(w)[:, None] * Hm)
            Pb = np.linalg.inv(np.linalg.inv(Pp) + J)
        else:
            Pb = Pp
        Pb = 0.5 * (Pb + Pb.T)
        out[k] = Pb[0, 0] + Pb[1, 1]
    return out          # trace of the ego position block (m^2)
