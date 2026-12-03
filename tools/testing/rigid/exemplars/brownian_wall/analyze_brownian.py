"""Analysis of the E5 pilot (Brownian motion of a free nanosphere).

  python3 analyze_brownian.py [fnum]

Bulk releases (rel_<fnum>_<v0/vth>_<seed>.npz):
  - releases at v0 = 3 vth along x: the ensemble-mean velocity decays as
    v0 exp(-t/tau) and the mean displacement grows as v0 tau (1-exp(-t/tau));
    tau is fitted to the mean velocity
  - releases from rest: the Langevin equation with friction M/tau and
    temperature T_eff = fnum T fixes the whole transition density
    (Chandrasekhar 1943; Ermak & Buckholz 1980), with theta = k T_eff/M:
      var v(t)  = theta (1 - e^-2t/tau)
      var x(t)  = theta tau^2 (2t/tau - 3 + 4 e^-t/tau - e^-2t/tau)
      cov(x,v)  = theta tau (1 - e^-t/tau)^2
    and every component is Gaussian; the three Cartesian components are
    pooled, so the test has no free parameter once tau is fixed by the
    v0 releases
  - rotation from rest: <w^2>/3 = (fnum k T/I)(1 - e^-2t/tau_r), tau_r
    from the initial heating rate (likewise tau for translation, as a
    check of fluctuation-dissipation); for a
    sphere with diffuse walls in a free-molecular gas, zeta_r =
    (2 pi/3) rho cbar a^4, so tau_r/tau = (3/(5 pi)) / (1/((4 pi/3)(1 +
    pi/8))) = 1.114
Wall runs (wall_<fnum>_<seed>.npz): see analyze_wall() below.
Prints a summary and writes brownian_pilot.json and brownian_pilot.png.
"""
import glob, json, math, sys
import numpy as np

KB = 1.380649e-23
T = 300.0


def load(pattern):
    runs = []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        runs.append({k: d[k] for k in d.files})
    return runs


def theory(t, tau, theta):
    e1, e2 = np.exp(-t / tau), np.exp(-2 * t / tau)
    return (theta * (1 - e2), theta * tau ** 2 * (2 * t / tau - 3 + 4 * e1 - e2),
            theta * tau * (1 - e1) ** 2)


def fit_tau(t, vm, v0, frac=0.15):
    m = np.cumprod(vm > frac * v0).astype(bool)
    m[0] = True
    tt, lv = t[m], np.log(vm[m] / v0)
    return -float((tt * tt).sum() / (tt * lv).sum())


def bulk(fnum):
    rest = load("rel_%g_0_*.npz" % fnum)
    v0r = load("rel_%g_3_*.npz" % fnum)
    out = {"fnum": fnum, "n_rest": len(rest), "n_v0": len(v0r)}
    if not v0r:
        return out
    dt = float(v0r[0]["dt_phys"])
    M = float(v0r[0]["M"])
    a = float(v0r[0]["a_phys"])
    theta = fnum * KB * T / M
    I = 0.4 * M * a * a
    n = min(len(r["step"]) for r in v0r)
    t = v0r[0]["step"][:n] * dt
    V = np.array([r["vx"][:n] for r in v0r])
    v0 = float(V[0, 0])
    tau = fit_tau(t, V.mean(0), v0)
    # jackknife error of tau
    tot = V.sum(0)
    tj = np.array([fit_tau(t, (tot - V[i]) / (len(V) - 1), v0)
                   for i in range(len(V))])
    tau_err = math.sqrt((len(V) - 1) / len(V) * ((tj - tj.mean()) ** 2).sum())
    X = np.array([r["x"][:n] - r["x"][0] for r in v0r])
    xm_th = v0 * tau * (1 - np.exp(-t / tau))
    out.update(dt=dt, M=M, a=a, theta=theta, v0=v0, tau=tau, tau_err=tau_err,
               tau_steps=tau / dt, deleted_v0=int(sum(r["ndel"][-1] for r in v0r)))
    # friction against Epstein (diffuse, full accommodation)
    nrho = float(v0r[0]["nrho"]) / float(v0r[0]["scale"]) ** -3 \
        if "scale" in v0r[0] else float(v0r[0]["nrho"])
    m_ar = 6.63e-26
    cbar = math.sqrt(8 * KB * T / (math.pi * m_ar))
    zeta_ep = 4 * math.pi / 3 * a * a * nrho * m_ar * cbar * (1 + math.pi / 8)
    out.update(zeta=M / tau, zeta_epstein=zeta_ep, zeta_ratio=M / tau / zeta_ep)
    # mean displacement of the v0 releases at t = 1, 3 tau
    for k in (1, 3):
        i = min(int(round(k * tau / dt)), n - 1)
        out["xmean_%dtau" % k] = [float(X[:, i].mean()),
                                  float(X[:, i].std(ddof=1) / math.sqrt(len(X))),
                                  float(xm_th[i])]
    if rest:
        n = min(len(r["step"]) for r in rest)
        t = rest[0]["step"][:n] * dt
        vv, xx, xv, k4 = [], [], [], []
        for c, xc in (("vx", "x"), ("vy", "y"), ("vz", "z")):
            Vc = np.array([r[c][:n] for r in rest])
            Xc = np.array([r[xc][:n] - r[xc][0] for r in rest])
            vv.append((Vc ** 2).mean(0))
            xx.append((Xc ** 2).mean(0))
            xv.append((Xc * Vc).mean(0))
            k4.append((Vc ** 4).mean(0) / (Vc ** 2).mean(0) ** 2)
        vv, xx, xv, k4 = [np.mean(q, axis=0) for q in (vv, xx, xv, k4)]
        nsamp = 3 * len(rest)
        th_v, th_x, th_c = theory(t, tau, theta)
        rows = []
        for k in (0.25, 0.5, 1, 2, 3, 5, 8):
            i = min(int(round(k * tau / dt)), n - 1)
            if i == 0:
                continue
            ev = math.sqrt(2.0 / nsamp)      # relative error of a variance
            rows.append({"t_over_tau": k, "var_v": float(vv[i] / th_v[i]),
                         "var_x": float(xx[i] / th_x[i]),
                         "cov_xv": float(xv[i] / th_c[i]),
                         "kurtosis_v": float(k4[i]), "rel_err": ev})
        out["rest"] = rows
        # rotation from rest
        W2 = np.mean([np.array([r[c][:n] ** 2 for r in rest]).mean(0)
                      for c in ("wx", "wy", "wz")], axis=0)
        wth = fnum * KB * T / I
        y = W2 / wth
        # relaxation times from the initial heating rate, which does not
        #   depend on the asymptote: <q^2>/theta_q ~ 2 t/tau_q for t << tau_q
        early = (t > 0) & (t <= 0.2 * tau)
        taur = float(2 * (t[early] ** 2).sum() / (t[early] * y[early]).sum())
        taut = float(2 * (t[early] ** 2).sum()
                     / (t[early] * vv[early] / theta).sum())
        late = t > 5 * tau
        out.update(tau_r=taur, tau_r_over_tau=taur / tau,
                   tau_t_slope_over_tau=taut / tau,
                   tau_r_over_tau_theory=(3 / (5 * math.pi)) * (4 * math.pi / 3)
                   * (1 + math.pi / 8),
                   equip_trans=float(vv[late].mean() / theta),
                   equip_rot=float(y[late].mean()),
                   deleted_rest=int(sum(r["ndel"][-1] for r in rest)))
        out["_series"] = {"t": t / tau, "vv": vv / theta, "xx": xx / (theta * tau ** 2),
                          "xv": xv / (theta * tau), "th_v": th_v / theta,
                          "th_x": th_x / (theta * tau ** 2),
                          "th_c": th_c / (theta * tau), "w2": y,
                          "vmean": V.mean(0) / v0, "t_v0": t / tau}
    return out


def analyze_wall(fnum, kpush, cutoff):
    """Equilibrium near the six walls: the height distribution of the
    sphere along each axis must be exp(-U/kT_eff) with U the push-off
    potential of the frozen mesh (push_potential.py) and uniform beyond
    the cutoff; the velocity variance must be k T_eff/M at every height."""
    runs = load("wall_%g_*.npz" % fnum)
    if not runs:
        return None
    import push_potential as pp
    a = float(runs[0]["a_phys"])
    L = float(runs[0]["L_phys"])
    M = float(runs[0]["M"])
    theta = fnum * KB * T / M
    kT = fnum * KB * T
    C = pp.corners("data.sphere_hull", a)
    skip = 4000
    gaps, vels = [], []
    for r in runs:
        for k, c in enumerate(("x", "y", "z")):
            q = r[c][skip:]
            v = r["v" + c][skip:]
            gaps.append(("lo", k, q - a, v))
            gaps.append(("hi", k, L - q - a, -v))
    # histogram of the gap to the nearest wall along each axis, pooled
    edges = np.linspace(-1.0e-9, 12.0e-9, 27)
    hist = np.zeros(len(edges) - 1)
    vsum = np.zeros(len(edges) - 1)
    for side, k, g, v in gaps:
        h, _ = np.histogram(g, edges)
        hist += h
        s, _ = np.histogram(g, edges, weights=v * v)
        vsum += s
    # far-field density per unit gap: from gaps 8-12 nm (beyond the cutoff)
    width = np.diff(edges)
    far = (edges[:-1] >= 8.0e-9)
    dens = hist / width
    norm = dens[far].mean()
    hc = 0.5 * (edges[1:] + edges[:-1])
    pred = []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        hh = np.linspace(lo_, hi_, 21)
        # each axis has its own corners; for the frozen orientation use
        #   the lo wall of z as representative (the mesh is symmetric
        #   enough that all six differ by a small fraction of a kT)
        U = np.array([pp.potential(C, h, a, kpush, cutoff) for h in hh]) / kT
        pred.append(np.exp(-U).mean())
    pred = np.array(pred)
    rows = []
    for i in range(len(hc)):
        rows.append({"gap_nm": hc[i] * 1e9, "density": float(dens[i] / norm),
                     "boltzmann": float(pred[i]),
                     "err": float(math.sqrt(max(hist[i], 1)) / width[i] / norm),
                     "vz2_over_theta": float(vsum[i] / max(hist[i], 1) / theta),
                     "n": int(hist[i])})
    return {"runs": len(runs), "steps_per_run": int(len(runs[0]["step"])),
            "deleted": int(sum(r["ndel"][-1] for r in runs)), "profile": rows}


if __name__ == "__main__":
    fnum = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    res = {}
    for f in (fnum, 3.0, 1.0):
        b = bulk(f)
        if b.get("n_v0"):
            res["bulk_%g" % f] = b
    for key, b in res.items():
        print("%s: %d rest, %d v0 releases; tau %.4g +- %.2g s (%.1f steps); "
              "zeta/zeta_Epstein %.4f; deleted %s" % (
                  key, b["n_rest"], b["n_v0"], b["tau"], b["tau_err"],
                  b["tau_steps"], b["zeta_ratio"],
                  b.get("deleted_rest", 0) + b["deleted_v0"]))
        for k in ("xmean_1tau", "xmean_3tau"):
            m, e, th = b[k]
            print("   %s: <x> = %.4g +- %.2g, theory %.4g" % (k, m, e, th))
        for r in b.get("rest", []):
            print("   t/tau %4.2f: var v %.3f, var x %.3f, cov %.3f of theory "
                  "(+-%.3f); kurtosis %.2f" % (r["t_over_tau"], r["var_v"],
                                               r["var_x"], r["cov_xv"],
                                               r["rel_err"], r["kurtosis_v"]))
        if "tau_r" in b:
            print("   heating-rate times: translation %.3f tau (theory 1), "
                  "rotation %.3f tau (theory %.3f); late-time equipartition "
                  "trans %.3f rot %.3f" % (b["tau_t_slope_over_tau"],
                                           b["tau_r_over_tau"],
                                           b["tau_r_over_tau_theory"],
                                           b["equip_trans"], b["equip_rot"]))
    import run_brownian as rb
    w = analyze_wall(fnum, rb.PUSH_K30 * fnum / 10.0, rb.PUSH_CUT)
    if w:
        res["wall"] = w
        print("wall: %d runs x %d outputs, deleted %d" % (
            w["runs"], w["steps_per_run"], w["deleted"]))
        for r in w["profile"]:
            print("   gap %5.2f nm: density %.3f +- %.3f, Boltzmann %.3f; "
                  "<v^2>/theta %.3f (n %d)" % (r["gap_nm"], r["density"], r["err"],
                                              r["boltzmann"], r["vz2_over_theta"],
                                              r["n"]))
    series = {k: v.pop("_series", None) for k, v in res.items()
              if isinstance(v, dict)}
    json.dump(res, open("brownian_pilot.json", "w"), indent=1)
    np.savez("brownian_series.npz", **{k: np.array(list(v.values()), dtype=object)
                                       for k, v in series.items() if v})
