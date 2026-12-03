"""Analysis of the step 0a pilot (plate array after Taguchi & Aoki 2015):
recomputes every result from the SPARTA logs and writes pilot.json, a
table on stdout, pilot_table.tex and plate_array_pilot.png.

Fixed array: mean force on the plate at each wall speed, from every
fixed*_ and gridoff*_ log of a case; the terminal speed v*_fixed is the
zero of a weighted straight-line fit.  Free array: mean plate velocity V
after the start-up, from every free*_ log of a case (replicates are
pooled, weighted by their length); v*_free = uw - <V>.

Errors.  Both calculations measure the same zero-frequency friction
zeta0 = dF/du_w (the slope of the fit), and the fluctuation-dissipation
theorem at the effective temperature F_num T0 then fixes the error of a
mean over a time T: sigma_F = (2 F_num k T0 zeta0 / T)^1/2 for the force
on the fixed plate and sigma_V = (2 F_num k T0 / (zeta0 T))^1/2 for the
velocity of the free one (2 D / T, D = F_num k T0 / zeta0).  These are
the primary errors.  Direct estimates are printed as a check: 40 block
means of the force (too large, because the force is anticorrelated over
the momentum-relaxation time of the channel; long blocks agree with the
theory) and the integrated autocorrelation time of V (too small, because
the friction of the plate against the nearby gas exceeds its friction
against the walls, and the slow tail is lost in the noise).  With three or
more free runs of a case the error of their mean is also taken from their
scatter, and the larger of that and the theory is used."""
import glob, json, math, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import run_plate_array as r

TABLE1 = {0.05: 2.385, 0.06: 2.617, 0.07: 2.804, 0.08: 2.995, 0.09: 3.149,
          0.1: 3.317, 0.15: 3.826, 0.2: 4.165, 0.3: 4.584, 0.4: 4.826,
          0.5: 4.981}
# viscosity-matched over hard-sphere mean free path (1.905 for HS argon)
VFAC = (3.0 / math.sqrt(math.pi) * r.MU0 * r.C2 / (r.KB * r.T0)
        * math.sqrt(2.0) * math.pi * r.D_HS ** 2)
_K = np.array(sorted(TABLE1))


def es(kn):
    """ES-BGK terminal speed of Table I, interpolated in log Kn (None
    outside the table)"""
    if kn < _K[0] * 0.999 or kn > _K[-1] * 1.001:
        return None
    return float(np.interp(math.log(kn), np.log(_K), [TABLE1[k] for k in _K]))


def wall_speed(log):
    for line in open(log):
        m = re.match(r"\s*surf_collide\s+wall\s+diffuse\s+\S+\s+\S+\s+"
                     r"translate\s+(\S+)", line)
        if m and "$" not in m.group(1):
            return float(m.group(1))
    raise ValueError(log)


def mean_err_tau(x):
    """mean and its error from the integrated autocorrelation time"""
    v = x - x.mean()
    n = len(v)
    c = np.array([np.mean(v[:n - k] * v[k:]) for k in range(min(2000, n // 4))])
    c /= c[0]
    cut = int(np.argmax(c < 0)) if (c < 0).any() else len(c)
    tint = 1.0 + 2.0 * c[1:cut].sum()
    return float(x.mean()), float(x.std() * math.sqrt(tint / n)), float(tint)


def blocks(x, nb=40):
    b = np.array([q.mean() for q in np.array_split(x, nb)])
    return float(x.mean()), float(b.std(ddof=1) / math.sqrt(nb))


def fit(pts):
    vw, fm, fe = (np.array(c) for c in zip(*pts))
    w = 1.0 / fe ** 2
    v0 = float(np.average(vw, weights=w))
    A = np.vstack([np.ones_like(vw), vw - v0]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, b = cov @ (A.T @ (w * fm))
    chi2 = float(np.sum(w * (fm - a - b * (vw - v0)) ** 2))
    return v0, a, b, cov, chi2


def fdt_fit(pts, fnum, p0, b=1.0e-3):
    """pts: (wall speed, mean F/(p0 D), averaging time); iterate the
    slope and the fluctuation-dissipation errors to convergence"""
    for _ in range(8):
        zeta = b * p0 * r.D
        fe = [math.sqrt(2 * fnum * r.KB * r.T0 * zeta / T) / (p0 * r.D)
              for _, _, T in pts]
        v0, a, b, cov, chi2 = fit([(u, f, e) for (u, f, _), e in zip(pts, fe)])
    return v0, a, b, cov, chi2, fe


out = []
for jf in sorted(glob.glob("stage2_*.json")):
    x = json.load(open(jf))
    if "free" not in x:
        continue
    tag = "%g%s" % (x["Kn"], x["map"])
    p = x["params"]
    skip = x["skip"]
    dt = p["dt"]
    p0 = p["nrho"] * r.KB * r.T0
    fkT = p["fnum"] * r.KB * r.T0
    pts, pts_blk = [], []
    for lg in sorted(glob.glob("log.fixed*_" + tag) + glob.glob("log.gridoff*_" + tag)):
        if "Loop time" not in open(lg).read():
            continue                      # still running
        s = r.read_stats(lg)
        F = np.array(s["f_fa[1]"])[skip // 10:] / (p0 * r.D)
        fm, fe = blocks(F)
        pts.append((wall_speed(lg), fm, len(F) * 10 * dt))
        pts_blk.append((wall_speed(lg), fm, fe))
    v0, a, b, cov, chi2, fe_fdt = fdt_fit(pts, p["fnum"], p0)
    vfix = v0 - a / b
    J = np.array([-1.0 / b, a / b ** 2])
    efix = math.sqrt(J @ cov @ J)
    zeta0 = b * p0 * r.D
    # the same fit with block errors, for comparison
    v0b, ab, bb, covb, chi2b = fit(pts_blk)
    Jb = np.array([-1.0 / bb, ab / bb ** 2])
    efix_blk = math.sqrt(Jb @ covb @ Jb)
    # free runs, pooled
    runs = []
    for lg in sorted(glob.glob("log.free*_" + tag)):
        if "Loop time" not in open(lg).read():
            continue
        s, _ = r.read_all(lg)
        st = np.array(s["Step"])
        V = np.array(s["f_1[4]"])[st > skip]
        vm, verr_acf, tint = mean_err_tau(V)
        uw = wall_speed(lg)
        T = len(V) * 10 * dt
        runs.append({"log": lg, "vfree": uw - vm, "T": T, "uw": uw,
                     "err_fdt": math.sqrt(2 * fkT / (zeta0 * T)),
                     "err_acf": verr_acf,
                     "x_range_mm": [1e3 * min(s["f_1[1]"]), 1e3 * max(s["f_1[1]"])],
                     "y_max_mm": 1e3 * float(np.abs(s["f_1[2]"]).max()),
                     "deleted": int(s["f_1"][-1]),
                     "kT_ratio": float(p["M"] * V.var() / fkT)})
    Ttot = sum(q["T"] for q in runs)
    vfree = sum(q["vfree"] * q["T"] for q in runs) / Ttot
    verr = math.sqrt(2 * fkT / (zeta0 * Ttot))
    verr_acf = math.sqrt(sum((q["err_acf"] * q["T"]) ** 2 for q in runs)) / Ttot
    # scatter of the free runs about their mean, against the FDT errors;
    # with three or more runs, also the error of the mean from the scatter
    vs = np.array([q["vfree"] for q in runs])
    ws = np.array([q["T"] for q in runs])
    ef = np.array([q["err_fdt"] for q in runs])
    run_chi2 = float((((vs - vfree) / ef) ** 2).sum())
    verr_sc = (math.sqrt(float((ws * (vs - vfree) ** 2).sum()) / ws.sum()
                         / (len(runs) - 1) * (ws ** 2).sum() / ws.sum() ** 2
                         * len(runs)) if len(runs) >= 3 else None)
    verr_fdt = verr
    if verr_sc:                           # the larger of the two
        verr = max(verr, verr_sc)
    # fixed-array force interpolated to the free terminal speed
    Ff = a + b * (vfree - v0)
    Fe = math.sqrt(np.array([1, vfree - v0]) @ cov @ np.array([1, vfree - v0]))
    c2 = r.C2 / 100
    knh = p["lhs"] / r.D
    out.append({"Kn": x["Kn"], "map": x["map"], "ES": TABLE1[x["Kn"]],
                "KnH": knh, "ES_at_KnH": es(knh), "ES_visc": es(knh * VFAC),
                "fixed": vfix / c2, "fixed_err": efix / c2,
                "fixed_err_blocks": efix_blk / c2,
                "free": vfree / c2, "free_err": verr / c2,
                "free_err_fdt": verr_fdt / c2,
                "free_err_acf": verr_acf / c2,
                "free_err_scatter": verr_sc / c2 if verr_sc else None,
                "run_chi2": run_chi2, "run_dof": len(runs) - 1,
                "diff_sigma": (vfree - vfix) / math.hypot(verr, efix),
                "F_at_free": Ff, "F_at_free_err": Fe, "fit_chi2": chi2,
                "fit_dof": len(pts) - 2, "zeta0": zeta0,
                "npoints": len(pts), "points": pts_blk, "fdt_force_err": fe_fdt,
                "uw_free": runs[0]["uw"], "free_runs": runs,
                "particles": p["npart"], "ppc": x["ppc"]})
json.dump(out, open("pilot.json", "w"), indent=1)

print("%-4s %s %6s %7s %15s %15s %7s %8s %8s" % (
    "Kn", "map", "l_HS/D", "ES", "fixed", "free", "f-f/sig", "vs ES(H)",
    "vs ES(V)"))
for o in sorted(out, key=lambda o: (o["map"], -o["Kn"])):
    pct = lambda e: "%+7.1f%%" % (100 * (o["free"] / e - 1)) if e else "     --"
    print("%-4g %s   %6.4f %6.3f  %6.3f+-%5.3f  %6.3f+-%5.3f  %+6.2f %s %s" % (
        o["Kn"], o["map"], o["KnH"], o["ES"], o["fixed"], o["fixed_err"],
        o["free"], o["free_err"], o["diff_sigma"], pct(o["ES_at_KnH"]),
        pct(o["ES_visc"])))
chi = sum(o["diff_sigma"] ** 2 for o in out)
print("sum of squared free-fixed deviations: %.2f for %d cases" % (chi, len(out)))
print("fixed-array fits: chi2 %.2f for %d degrees of freedom" % (
    sum(o["fit_chi2"] for o in out), sum(o["fit_dof"] for o in out)))
print("scatter of free runs about their means (FDT errors): chi2 %.2f for %d "
      "degrees of freedom" % (sum(o["run_chi2"] for o in out),
                              sum(o["run_dof"] for o in out)))
for o in out:
    if o["free_err_scatter"]:
        print("  %g%s: %d free runs, error of the mean from their scatter %.3f, "
              "FDT %.3f" % (o["Kn"], o["map"], len(o["free_runs"]),
                            o["free_err_scatter"], o["free_err_fdt"]))
for o in sorted(out, key=lambda o: o["KnH"]):
    print("  l_HS/D %.4f: errors fixed %.3f (blocks %.3f), free %.3f (acf %.3f); "
          "M<V'^2>/(F_num k T0) %s; free runs %d" % (
              o["KnH"], o["fixed_err"], o["fixed_err_blocks"], o["free_err"],
              o["free_err_acf"], " ".join("%.2f" % q["kT_ratio"] for q in o["free_runs"]),
              len(o["free_runs"])))

# figure
T1 = np.array(sorted(TABLE1.items()))
fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.0))
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
kk = np.exp(np.linspace(np.log(_K[0]), np.log(_K[-1]), 200))
ax[0].plot(kk, [es(k) for k in kk], "-", color=INK, lw=1.2,
           label=r"ES-BGK (Taguchi & Aoki) at $\mathrm{Kn}=\ell_{\rm HS}/D$")
kv = kk[kk * VFAC <= _K[-1]]
ax[0].plot(kv, [es(k * VFAC) for k in kv], "--", color=INK2, lw=1.2,
           label="ES-BGK at the same viscosity")
oo = sorted(out, key=lambda o: o["KnH"])
kn = np.array([o["KnH"] for o in oo])
ax[0].errorbar(kn * 0.975, [o["free"] for o in oo], [o["free_err"] for o in oo],
               fmt="o", color=BLUE, ms=6, lw=1.5, capsize=2,
               label="SPARTA, free array")
ax[0].errorbar(kn * 1.025, [o["fixed"] for o in oo],
               [o["fixed_err"] for o in oo], fmt="s", mfc="white", mew=1.5,
               color=ORANGE, ms=6, lw=1.5, capsize=2,
               label="SPARTA, fixed array at zero force")
ax[0].set_xscale("log")
ax[0].set_xticks([0.05, 0.1, 0.2, 0.5])
ax[0].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_xlabel(r"$\ell_{\rm HS}/D$ (hard-sphere mean free path)")
ax[0].set_ylabel(r"$100\,v^*/(2RT_0)^{1/2}$")
ax[0].set_title(r"(a) Terminal speed, $T_1/T_0=2$, $H/D=L/D=4$", fontsize=10)
ax[0].legend(fontsize=7, frameon=False)
for a_ in ax:
    a_.grid(True, color="#e6e6e6", lw=0.6)
    a_.set_axisbelow(True)
    for sp in ("top", "right"):
        a_.spines[sp].set_visible(False)

pick = sys.argv[1] if len(sys.argv) > 1 else "0.1H"
o = [q for q in out if "%g%s" % (q["Kn"], q["map"]) == pick][0]
x = json.load(open("stage2_%s.json" % pick))
s, _ = r.read_all("log.free_" + pick)
t = np.array(s["Step"]) * x["params"]["dt"] * 1e3
vrel = (o["uw_free"] - np.array(s["f_1[4]"])) / r.C2 * 100
nb = 200
ax[1].plot(t, vrel, "-", lw=0.3, color=BLUE, alpha=0.3)
ax[1].plot(t[nb - 1:], np.convolve(vrel, np.ones(nb) / nb, mode="valid"), "-",
           lw=1.5, color=BLUE, label="free plate (2000-step running mean)")
ax[1].axhline(o["fixed"], color=ORANGE, lw=1.5, label="fixed array, zero mean force")
ax[1].axhline(o["ES_at_KnH"], color=INK, lw=1.2,
              label=r"ES-BGK at $\mathrm{Kn}=\ell_{\rm HS}/D$")
if o["ES_visc"]:
    ax[1].axhline(o["ES_visc"], color=INK2, lw=1.2, ls="--",
                  label="ES-BGK at the same viscosity")
ax[1].axvline(x["skip"] * x["params"]["dt"] * 1e3, color="0.6", lw=0.8)
ax[1].set_xlabel("time (ms)")
ax[1].set_ylabel(r"$100\,(u_w - V)/(2RT_0)^{1/2}$")
ax[1].set_title(r"(b) Free plate, $\ell_{\rm HS}/D = %.3g$" % o["KnH"],
                fontsize=10)
lo, hi = ax[1].get_ylim()
ax[1].set_ylim(lo, hi + 0.45 * (hi - lo))
ax[1].legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
fig.tight_layout()
fig.savefig("plate_array_pilot.png", dpi=150)

# rows of the paper's table: l_HS/D, viscosity-matched Kn, ES-BGK at each,
# free, fixed, (free - fixed)/sigma
with open("pilot_table.tex", "w") as f:
    for o in sorted(out, key=lambda o: o["KnH"]):
        e = lambda v: "%.3f" % v if v else "---"
        f.write("%s & %.3g & %s & %s & $%.3f\\pm%.3f$ & $%.3f\\pm%.3f$ & "
                "$%s$\\\\\n" % (("%.4f" % o["KnH"]).rstrip("0").rstrip("."),
                                   o["KnH"] * VFAC, e(o["ES_at_KnH"]),
                                   e(o["ES_visc"]), o["free"], o["free_err"],
                                   o["fixed"], o["fixed_err"],
                                   "%+.1f" % o["diff_sigma"]
                                   if abs(o["diff_sigma"]) >= 0.05 else "0.0"))
