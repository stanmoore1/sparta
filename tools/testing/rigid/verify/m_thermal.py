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
NEQ, NOUT_EQ, NSEED_EQ = 25000, 10, 4
NDECAY, NOUT_DECAY, NSEED, V0 = 400, 2, 8, 60.0
FIT_STEPS = 40          # decay fit window, about one relaxation time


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


def thermal(exe, plt):
    teff = FNUM * KB * T
    out, worst_z, worst_fdt, deleted = {}, 0.0, 0.0, 0
    fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.0))
    for k, model in enumerate(("specular", "diffuse")):
        # NSEED_EQ independent equilibrium runs, each with its first 10%
        #   discarded; temperatures from velocity fluctuations about each
        #   run's mean, autocorrelation summed over runs and components
        lags = 60
        c = np.zeros(lags)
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
            for x in (vx, vy):
                n = len(x)
                c += np.array([np.mean(x[:n - i] * x[i:])
                               for i in range(lags)])
        ttr, ttr_e = _blocks(np.concatenate(etr))
        trot, trot_e = _blocks(np.concatenate(erot))
        c /= c[0]
        tl = np.arange(lags) * NOUT_EQ * DT
        sel = c > 0.1
        tau_eq = -1.0 / np.polyfit(tl[sel], np.log(c[sel]), 1)[0]

        # ensemble decay from v0
        runs = [_stats(exe, model, {"nsteps": NDECAY, "nout": NOUT_DECAY,
                                    "v0": V0, "seed": 1000 + j})
                for j in range(1, NSEED + 1)]
        t = runs[0]["Step"] * DT
        v = np.mean([r["f_1[4]"] for r in runs], axis=0)
        deleted += sum(int(r["f_1"][-1]) for r in runs)
        win = (runs[0]["Step"] > 0) & (runs[0]["Step"] <= FIT_STEPS)
        tau_d = -1.0 / np.polyfit(t[win], np.log(v[win]), 1)[0]

        z = max(abs(ttr - 1) / ttr_e, abs(trot - 1) / trot_e)
        worst_z = max(worst_z, z)
        worst_fdt = max(worst_fdt, abs(tau_d / tau_eq - 1))
        out[model] = {"T_trans_over_fnumT": [ttr, ttr_e],
                      "T_rot_over_fnumT": [trot, trot_e],
                      "tau_equilibrium_vacf": tau_eq,
                      "tau_decay": tau_d, "ratio": tau_d / tau_eq}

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
    ax[0].set_title("Equilibrium, exponential fit (lines)")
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
                  "relaxation time: specular %.3f, diffuse %.3f; %d deleted"
                  % (sp["T_trans_over_fnumT"][0], sp["T_trans_over_fnumT"][1],
                     sp["T_rot_over_fnumT"][0], sp["T_rot_over_fnumT"][1],
                     df["T_trans_over_fnumT"][0], df["T_trans_over_fnumT"][1],
                     df["T_rot_over_fnumT"][0], df["T_rot_over_fnumT"][1],
                     sp["ratio"], df["ratio"], deleted),
        "plot": path,
    }, worst_z
