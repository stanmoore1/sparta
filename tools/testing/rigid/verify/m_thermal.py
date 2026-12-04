"""Step 12: equipartition and fluctuation-dissipation of a free body.

A free body exchanging momentum with simulation particles of mass
fnum*m equilibrates at the effective temperature fnum*T.  If the gas-body
coupling (moving-wall collisions with the recoil correction, impulses
applied by velocity Verlet) satisfies fluctuation-dissipation at that
temperature, then
  - equipartition: <M (vx^2+vy^2)>/2 = fnum k T and <I wz^2> = fnum k T
  - the mean velocity of a body released at v0 decays with the same
    relaxation time tau = M/zeta as the equilibrium velocity
    autocorrelation
for specular and for diffuse walls.  Simulated diffusion coefficients
are then fnum times the physical ones.
"""

import numpy as np

import vlib

KB = 1.380649e-23
T = 300.0
FNUM = 2.0e15
MASS = 2.325e-26
R = 1000.0
DT = 4.0e-5
M = R * FNUM * MASS
IZZ = M / 6.0
NEQ, NOUT_EQ, NSEED_EQ = 25000, 2, 16
NDECAY, NOUT_DECAY, NSEED, V0 = 400, 2, 256, 60.0
# both relaxation times are fitted over the same window, 0 < t <= FIT_STEPS
#   steps, about one relaxation time.  The fitted decay time of the mean of
#   NSEED releases scatters by about 0.6 / sqrt(NSEED): 8 releases give 20%,
#   too coarse to test anything.
FIT_STEPS = 40
NBLOCK_EQ = 5           # jackknife blocks per equilibrium run


def _stats(exe, model, extra):
    v = {"model": model}
    v.update(extra)
    rc, out = vlib.run(exe, "in.verify.equip", v, timeout=14400)
    if rc:
        raise RuntimeError(out[-2000:])
    return vlib.stats(out)


def _blocks(x, n=40):
    b = np.array([c.mean() for c in np.array_split(x, n)])
    return float(x.mean()), float(b.std(ddof=1) / np.sqrt(n))


def _tau(t, y):
    """Relaxation time of an exponential fitted to y(t) > 0."""
    return -1.0 / np.polyfit(t, np.log(y), 1)[0]


def _jackknife(est, n):
    """Jackknife estimate and standard error of est(leave-one-out index)."""
    th = np.array([est(i) for i in range(n)])
    return float(np.sqrt((n - 1) / n * np.sum((th - th.mean()) ** 2)))


def thermal(exe, plt):
    teff = FNUM * KB * T
    out, worst_z, worst_fdt, deleted = {}, 0.0, 0.0, 0
    fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.0))
    for k, model in enumerate(("specular", "diffuse")):
        # NSEED_EQ independent equilibrium runs, each with its first 10%
        #   discarded; temperatures from velocity fluctuations about each
        #   run's mean.  The velocity autocorrelation is formed in
        #   NBLOCK_EQ blocks per run, for a jackknife over blocks.
        lags = 3 * FIT_STEPS // NOUT_EQ + 1
        cblk = []
        etr, erot = [], []
        for j in range(NSEED_EQ):
            s = _stats(exe, model, {"nsteps": NEQ, "nout": NOUT_EQ,
                                    "seed": 2000 + j})
            cut = len(s["Step"]) // 10
            vx, vy, wz = (s[k][cut:] for k in ("f_1[4]", "f_1[5]", "f_1[15]"))
            deleted += int(s["f_1"][-1])
            vx, vy, wz = vx - vx.mean(), vy - vy.mean(), wz - wz.mean()
            etr.append(0.5 * M * (vx ** 2 + vy ** 2) / teff)
            erot.append(IZZ * wz ** 2 / teff)
            for bx, by in zip(np.array_split(vx, NBLOCK_EQ),
                              np.array_split(vy, NBLOCK_EQ)):
                cb = np.zeros(lags)
                for x in (bx, by):
                    n = len(x)
                    cb += np.array([np.mean(x[:n - i] * x[i:])
                                    for i in range(lags)])
                cblk.append(cb)
        ttr, ttr_e = _blocks(np.concatenate(etr))
        trot, trot_e = _blocks(np.concatenate(erot))
        cblk = np.array(cblk)
        csum = cblk.sum(axis=0)
        c = csum / csum[0]
        tl = np.arange(lags) * NOUT_EQ * DT
        sel = (tl > 0) & (tl <= FIT_STEPS * DT)
        tau_eq = _tau(tl[sel], c[sel])

        def tau_eq_without(i):
            ci = csum - cblk[i]
            return _tau(tl[sel], (ci / ci[0])[sel])
        tau_eq_e = _jackknife(tau_eq_without, len(cblk))

        # ensemble decay from v0, the same fit window
        runs = [_stats(exe, model, {"nsteps": NDECAY, "nout": NOUT_DECAY,
                                    "v0": V0, "seed": 1000 + j})
                for j in range(1, NSEED + 1)]
        t = runs[0]["Step"] * DT
        vall = np.array([r["f_1[4]"] for r in runs])
        v = vall.mean(axis=0)
        deleted += sum(int(r["f_1"][-1]) for r in runs)
        win = (runs[0]["Step"] > 0) & (runs[0]["Step"] <= FIT_STEPS)
        tau_d = _tau(t[win], v[win])

        def tau_d_without(i):
            vi = (vall.sum(axis=0) - vall[i]) / (NSEED - 1)
            return _tau(t[win], vi[win])
        tau_d_e = _jackknife(tau_d_without, NSEED)
        ratio = tau_d / tau_eq
        ratio_e = ratio * np.hypot(tau_d_e / tau_d, tau_eq_e / tau_eq)

        z = max(abs(ttr - 1) / ttr_e, abs(trot - 1) / trot_e,
                abs(ratio - 1) / ratio_e)
        worst_z = max(worst_z, z)
        worst_fdt = max(worst_fdt, abs(ratio - 1))
        out[model] = {"T_trans_over_fnumT": [ttr, ttr_e],
                      "T_rot_over_fnumT": [trot, trot_e],
                      "tau_equilibrium_vacf": [tau_eq, tau_eq_e],
                      "tau_decay": [tau_d, tau_d_e],
                      "ratio": [ratio, ratio_e]}

        ax[0].plot(tl * 1e3, c, "o", ms=3, color="C%d" % k,
                   label="%s: VACF" % model)
        ax[0].plot(tl * 1e3, np.exp(-tl / tau_eq), "-", lw=0.8,
                   color="C%d" % k)
        ax[1].plot(t * 1e3, v / V0, ".", ms=3, color="C%d" % k,
                   label="%s: mean of %d releases" % (model, NSEED))
        ax[1].plot(t * 1e3, np.exp(-t / tau_eq), "-", lw=0.8,
                   color="C%d" % k)
    ax[0].set_xlabel("lag (ms)")
    ax[0].set_ylabel("velocity autocorrelation")
    ax[0].set_title("Equilibrium, exponential fit to one relaxation "
                    "time (lines)")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("time (ms)")
    ax[1].set_ylabel("<vx> / v0")
    ax[1].set_xlim(0, NDECAY * DT * 1e3 / 2)
    ax[1].set_title("Release at %g m/s; lines: exp(-t/tau) with the\n"
                    "equilibrium tau (no fit)" % V0)
    ax[1].legend(fontsize=8)
    path = vlib.savefig(plt, fig, "12_equipartition_fdt.png")

    sp, df = out["specular"], out["diffuse"]
    return {
        "quantity": "equipartition at fnum*T and fluctuation-dissipation "
                    "of a free body (2d square, M = 1000 fnum m)",
        "ground_truth": "<M v^2>/2 = fnum k T per 2 dof, <I w^2> = fnum k T; "
                        "decay time of a released body = relaxation time "
                        "of the equilibrium velocity autocorrelation",
        "analytic": 1.0, "measured": worst_z, "rel_error": worst_fdt,
        "models": out, "deleted_particles": deleted,
        "fdt_max_deviation": worst_fdt,
        "detail": "T/(fnum T): specular trans %.3f+-%.3f rot %.3f+-%.3f, "
                  "diffuse trans %.3f+-%.3f rot %.3f+-%.3f; decay/equilibrium "
                  "relaxation time (%d releases, fit to %d steps): specular "
                  "%.3f+-%.3f, diffuse %.3f+-%.3f; %d deleted"
                  % (sp["T_trans_over_fnumT"][0], sp["T_trans_over_fnumT"][1],
                     sp["T_rot_over_fnumT"][0], sp["T_rot_over_fnumT"][1],
                     df["T_trans_over_fnumT"][0], df["T_trans_over_fnumT"][1],
                     df["T_rot_over_fnumT"][0], df["T_rot_over_fnumT"][1],
                     NSEED, FIT_STEPS, sp["ratio"][0], sp["ratio"][1],
                     df["ratio"][0], df["ratio"][1], deleted),
        "plot": path,
    }, worst_z
