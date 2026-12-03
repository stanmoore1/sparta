"""Stage 2: terminal speed of the plate array at one Kn (T1/T0 = 2,
H/D = L/D = 4), by two routes that must agree.

  python3 stage2.py <Kn> <map V|H>

Fixed array: the mean force on a fixed plate at wall speeds 0.86 and 1.06
times Taguchi & Aoki's v* (Table I), then at the interpolated zero; the
zero of a weighted straight-line fit through the three is v*_fixed.

Free array: the walls move at v*_fixed and the plate is free; it does not
drift on average if the two calculations agree.  v*_free = uw - <V>."""
import json, math, os, sys
import numpy as np
import run_plate_array as r

EXE = os.environ.get("SPARTA_EXE", "spa_mpi")
MPI = os.environ.get("SPARTA_MPI", "mpirun -np 4")
TABLE1 = {0.05: 2.385, 0.1: 3.317, 0.2: 4.165, 0.3: 4.584, 0.5: 4.981}
NOUT = 10
NBLK = 40
# particles per cell and averaging steps: more particles and fewer steps
#   at large Kn keep the precision and cost while limiting the Brownian
#   wander of the free plate along the channel (it may not cross the
#   periodic boundary)
RUN = {(0.5, "V"): (60, 25000), (0.5, "H"): (60, 25000),
       (0.2, "H"): (60, 20000), (0.2, "V"): (30, 40000),
       (0.1, "H"): (30, 30000), (0.1, "V"): (15, 40000)}

kn = float(sys.argv[1])
mp = sys.argv[2]
ppc, navg = RUN[(kn, mp)]
p = r.params(kn, mp, ppc)
ves = TABLE1[kn] / 100 * r.C2
skip = int(math.ceil(5 * max(p["efold_steps"], 1500) / 1000.0)) * 1000
p0 = p["nrho"] * r.KB * r.T0
tag = "%g%s" % (kn, mp)
res = {"Kn": kn, "map": mp, "v_ES": ves, "C2": r.C2, "params": p,
       "ppc": ppc, "skip": skip, "navg": navg}


def blocks(x):
    b = np.array([c.mean() for c in np.array_split(x, NBLK)])
    return float(x.mean()), float(b.std(ddof=1) / math.sqrt(NBLK))


def fixed(vw, j):
    p_, s = r.run(EXE, MPI, kn, mp, 0, vw, 0.5 * vw, skip + navg, NOUT,
                  301 + j, ppc=ppc, tag="fixed%d_%s" % (j, tag))
    F = np.array(s["f_fa[1]"])[skip // NOUT:] / (p0 * r.D)
    fm, fe = blocks(F)
    print("fixed", vw, fm, fe, flush=True)
    return (vw, fm, fe)


def zero(pts):
    vw, fm, fe = (np.array(c) for c in zip(*pts))
    w = 1.0 / fe ** 2
    v0 = vw.mean()
    A = np.vstack([np.ones_like(vw), vw - v0]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    a, b = cov @ (A.T @ (w * fm))
    J = np.array([-1.0 / b, a / b ** 2])
    return float(v0 - a / b), float(math.sqrt(J @ cov @ J)), float(b)


pts = [fixed(0.86 * ves, 0), fixed(1.06 * ves, 1)]
v0, e0, b = zero(pts)
pts.append(fixed(v0, 2))
vfix, efix, b = zero(pts)
res["fixed"] = {"points": [list(map(float, q)) for q in pts],
                "slope_per_ms": b, "v": vfix, "err": efix,
                "vhat": vfix / r.C2 * 100, "vhat_err": efix / r.C2 * 100}
print("fixed", json.dumps(res["fixed"]), flush=True)
json.dump(res, open("stage2_%s.json" % tag, "w"), indent=1)

# free array, walls at v*_fixed
fkT = p["fnum"] * r.KB * r.T0
kpush = fkT / (8 * (2.0e-5) ** 2)            # y rms about 0.02 mm
p_, s = r.run(EXE, MPI, kn, mp, 1, vfix, 0.5 * vfix, navg, NOUT, 201,
              ppc=ppc, tag="free_" + tag,
              extra={"nskip": skip, "kpush": "%.6e" % kpush})
s, _ = r.read_all("log.free_" + tag)
step = np.array(s["Step"])
sel = step > skip
V = np.array(s["f_1[4]"])[sel]
vm, verr = blocks(V)
x = np.array(s["f_1[1]"])
y = np.array(s["f_1[2]"])
vfree = vfix - vm
res["free"] = {"v": vfree, "err": verr, "vhat": vfree / r.C2 * 100,
               "vhat_err": verr / r.C2 * 100, "uw": vfix,
               "mean_V": vm, "kpush": kpush,
               "x_range": [float(x.min()), float(x.max())],
               "y_rms": float(np.sqrt(np.mean(y[sel] ** 2))),
               "y_maxabs": float(np.abs(y).max()),
               "wz_max": float(np.abs(s["f_1[15]"]).max()),
               "deleted": int(s["f_1"][-1])}
res["free_minus_fixed_sigma"] = (vfree - vfix) / math.hypot(verr, efix)
print("free", json.dumps(res["free"]), flush=True)
print("free - fixed = %.2f sigma" % res["free_minus_fixed_sigma"], flush=True)
json.dump(res, open("stage2_%s.json" % tag, "w"), indent=1)
