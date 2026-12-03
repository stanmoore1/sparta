"""Analysis of the step 0a pilot (plate array after Taguchi & Aoki 2015):
recomputes every result from the SPARTA logs and writes pilot.json, a
table on stdout and plate_array_pilot.png.

Fixed array: mean force on the plate at each wall speed (block errors;
the force decorrelates in a few steps); the terminal speed v*_fixed is the
zero of a weighted straight-line fit.  Free array: mean plate velocity V
after the start-up, with its error from the integrated autocorrelation
time; v*_free = uw - <V>.  Also the mean force on the fixed array
interpolated to v*_free, which must vanish if the two agree."""
import glob, json, math, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_plate_array as r

TABLE1 = {0.05: 2.385, 0.06: 2.617, 0.07: 2.804, 0.08: 2.995, 0.09: 3.149,
          0.1: 3.317, 0.15: 3.826, 0.2: 4.165, 0.3: 4.584, 0.4: 4.826,
          0.5: 4.981}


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


out = []
for jf in sorted(glob.glob("stage2_*.json")):
    x = json.load(open(jf))
    if "free" not in x:
        continue
    tag = "%g%s" % (x["Kn"], x["map"])
    p = x["params"]
    skip = x["skip"]
    p0 = p["nrho"] * r.KB * r.T0
    pts = []
    for lg in sorted(glob.glob("log.fixed*_" + tag)):
        s = r.read_stats(lg)
        F = np.array(s["f_fa[1]"])[skip // 10:] / (p0 * r.D)
        fm, fe = blocks(F)
        pts.append((wall_speed(lg), fm, fe))
    v0, a, b, cov, chi2 = fit(pts)
    vfix = v0 - a / b
    J = np.array([-1.0 / b, a / b ** 2])
    efix = math.sqrt(J @ cov @ J)
    s, _ = r.read_all("log.free_" + tag)
    st = np.array(s["Step"])
    V = np.array(s["f_1[4]"])[st > skip]
    uw = wall_speed("log.free_" + tag)
    vm, verr, tint = mean_err_tau(V)
    vfree = uw - vm
    # fixed-array force interpolated to the free terminal speed
    Ff = a + b * (vfree - v0)
    Fe = math.sqrt(np.array([1, vfree - v0]) @ cov @ np.array([1, vfree - v0]))
    c2 = r.C2 / 100
    out.append({"Kn": x["Kn"], "map": x["map"], "ES": TABLE1[x["Kn"]],
                "fixed": vfix / c2, "fixed_err": efix / c2,
                "free": vfree / c2, "free_err": verr / c2,
                "diff_sigma": (vfree - vfix) / math.hypot(verr, efix),
                "F_at_free": Ff, "F_at_free_err": Fe, "fit_chi2": chi2,
                "npoints": len(pts), "points": pts, "uw_free": uw,
                "x_range_mm": [1e3 * min(s["f_1[1]"]), 1e3 * max(s["f_1[1]"])],
                "y_max_mm": 1e3 * float(np.abs(s["f_1[2]"]).max()),
                "deleted": int(s["f_1"][-1]),
                "particles": p["npart"], "ppc": x["ppc"],
                "steps_free": int(st[-1])})
json.dump(out, open("pilot.json", "w"), indent=1)

print("%-4s %s %7s %15s %15s %7s %6s" % ("Kn", "map", "ES", "fixed", "free",
                                          "f-f/sig", "ES dev"))
for o in sorted(out, key=lambda o: (o["map"], -o["Kn"])):
    print("%-4g %s   %6.3f  %6.3f+-%5.3f  %6.3f+-%5.3f  %+6.2f  %+5.1f%%" % (
        o["Kn"], o["map"], o["ES"], o["fixed"], o["fixed_err"], o["free"],
        o["free_err"], o["diff_sigma"], 100 * (o["free"] / o["ES"] - 1)))
chi = sum(o["diff_sigma"] ** 2 for o in out)
print("sum of squared free-fixed deviations: %.2f for %d runs" % (chi, len(out)))

# figure
T1 = np.array(sorted(TABLE1.items()))
fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.0))
ax[0].plot(T1[:, 0], T1[:, 1], "k-", lw=1.0, label="ES-BGK, Taguchi & Aoki (Table I)")
for mp, c, lab in (("V", "C0", "viscosity-matched Kn"), ("H", "C3", "hard-sphere Kn")):
    oo = sorted([o for o in out if o["map"] == mp], key=lambda o: o["Kn"])
    if not oo:
        continue
    kn = np.array([o["Kn"] for o in oo])
    ax[0].errorbar(kn * 0.97, [o["free"] for o in oo], [o["free_err"] for o in oo],
                   fmt="o", color=c, ms=5, capsize=2, label="SPARTA free array, " + lab)
    ax[0].errorbar(kn * 1.03, [o["fixed"] for o in oo], [o["fixed_err"] for o in oo],
                   fmt="s", mfc="none", color=c, ms=6, capsize=2,
                   label="SPARTA fixed array, zero force, " + lab)
ax[0].set_xscale("log")
ax[0].set_xlabel("Kn")
ax[0].set_ylabel(r"$100\,v^*/(2RT_0)^{1/2}$")
ax[0].set_title(r"(a) Terminal speed, $T_1/T_0=2$, $H/D=L/D=4$")
ax[0].legend(fontsize=7)

pick = sys.argv[1] if len(sys.argv) > 1 else "0.2V"
o = [q for q in out if "%g%s" % (q["Kn"], q["map"]) == pick][0]
x = json.load(open("stage2_%s.json" % pick))
s, _ = r.read_all("log.free_" + pick)
t = np.array(s["Step"]) * x["params"]["dt"] * 1e3
vrel = (o["uw_free"] - np.array(s["f_1[4]"])) / r.C2 * 100
nb = 200
ax[1].plot(t, vrel, "-", lw=0.3, color="C0", alpha=0.35,
           label="free plate, speed relative to the walls")
ax[1].plot(t[nb - 1:], np.convolve(vrel, np.ones(nb) / nb, mode="valid"), "-",
           lw=1.0, color="C0", label="2000-step running mean")
ax[1].axhline(o["fixed"], color="k", lw=1.0, label="fixed array, zero mean force")
ax[1].axhline(o["ES"], color="k", lw=1.0, ls="--", label="ES-BGK, Taguchi & Aoki")
ax[1].axvline(x["skip"] * x["params"]["dt"] * 1e3, color="0.6", lw=0.8)
ax[1].set_xlabel("time (ms)")
ax[1].set_ylabel(r"$100\,(u_w - V)/(2RT_0)^{1/2}$")
ax[1].set_title("(b) Free plate, Kn = %g (%s)" % (o["Kn"], "viscosity-matched"
                if o["map"] == "V" else "hard-sphere"))
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig("plate_array_pilot.png", dpi=150)
