"""Releases for exemplar E2a (damping anisotropy of a nanodumbbell).

  python3 run_dumbbell.py <surf> <dir x|y> <nrel> <seed0>

nrel independent releases of the body in data file <surf> with velocity
V0 along x (the long axis) or y, saved as rel_<surf>_<dir>_<seed>.npz.
Jobs run as independent single-rank SPARTA processes, NPROC at a time.
Environment: SPARTA_EXE (default ../../../../../src/spa_mpi), NPROC (4).

  python3 run_dumbbell.py analyze

fits exp(-Gamma t) to the ensemble-mean velocity of each set and prints
Gamma for each direction and body and the ratio Gamma_y/Gamma_x, with
jackknife errors over the releases.
"""
import glob, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("SPARTA_EXE",
                     os.path.join(HERE, "../../../../../src/spa_mpi"))
NPROC = int(os.environ.get("NPROC", "4"))

KB = 1.380649e-23
T = 293.0
P = 10.0 * 133.322            # 10 torr
NRHO = P / (KB * T)
MN2 = 4.65e-26
# the body coasts v0 M/zeta before it stops, which must stay well inside
#   the box (~160 nm of room); with that travel X and v0 the best signal
#   to noise of one release is v0/(kT/M)^1/2 = (v0 X zeta/kT)^1/2 ~ 14,
#   at M = X zeta/v0 (zeta ~ 5.5e-13 kg/s for the dumbbell)
M = 2.1e4 * MN2               # tau = M/zeta ~ 1.8 ns ~ 90 steps
DT = 2.0e-11                  # molecules move ~9 nm per step
V0 = 28.0                     # 0.06 cbar; (kT/M)^1/2 = 2.0 m/s
NSTEPS = 200                  # ~2.2 tau; travel ~50 nm
NOUT = 1
COLS = ["step", "np", "ndel", "x", "y", "z", "vx", "vy", "vz"]


def read_log(path):
    rows, on = [], False
    for line in open(path):
        w = line.split()
        if w[:2] == ["Step", "Np"]:
            on = True
            continue
        if on:
            if not w or w[0] == "Loop":
                on = False
                continue
            if len(w) == len(COLS):
                try:
                    rows.append([float(x) for x in w])
                except ValueError:
                    pass
    return np.array(rows)


def job(surf, d, seed):
    tag = "rel_%s_%s_%d" % (surf.replace("data.", ""), d, seed)
    log = "log." + tag
    var = {"surf": surf, "seed": seed, "nrho": "%.6e" % NRHO, "T": T,
           "M": "%.6e" % M, "dt": DT, "nsteps": NSTEPS, "nout": NOUT,
           "vx0": V0 if d == "x" else 0.0, "vy0": V0 if d == "y" else 0.0}
    cmd = [EXE, "-in", "in.dumbbell", "-log", log, "-screen", "none"]
    for k, v in var.items():
        cmd += ["-var", k, str(v)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    path = os.path.join(HERE, log)
    if r.returncode or "Loop time" not in open(path).read():
        return tag + " FAILED"
    a = read_log(path)
    np.savez_compressed(os.path.join(HERE, tag + ".npz"),
                        **{c: a[:, i] for i, c in enumerate(COLS)}, dt=DT,
                        M=M, v0=V0)
    os.remove(path)
    return tag + " done, deleted %d" % a[-1, 2]


def fit_gamma(t, v, v0):
    """least-squares fit of v0 exp(-g t) over the first ~2 relaxation
    times (a straight line in log(v/v0) where the mean is well above
    the noise)"""
    m = v > 0.15 * v0
    m[0] = True
    m = np.cumprod(m).astype(bool)
    tt, lv = t[m], np.log(np.clip(v[m], 1e-30, None) / v0)
    return -float((tt * lv).sum() / (tt * tt).sum())


def analyze():
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "rel_*.npz"))):
        name = os.path.basename(f)[4:].rsplit("_", 1)[0]     # surf_dir
        d = np.load(f)
        comp = "vx" if name.endswith("_x") else "vy"
        out.setdefault(name, []).append((d["step"] * float(d["dt"]),
                                         d[comp], float(d["v0"])))
    res = {}
    for name, runs in sorted(out.items()):
        t = runs[0][0]
        V = np.array([r[1] for r in runs])
        v0 = runs[0][2]
        g = fit_gamma(t, V.mean(0), v0)
        # jackknife over releases for the error of the ensemble fit
        n = len(V)
        tot = V.sum(0)
        gj = np.array([fit_gamma(t, (tot - V[i]) / (n - 1), v0)
                       for i in range(n)])
        err = math.sqrt((n - 1) / n * ((gj - gj.mean()) ** 2).sum())
        res[name] = (g, err, len(runs))
        print("%-20s n %3d  Gamma %.5e +- %.2e 1/s  (tau %.1f steps)"
              % (name, len(runs), g, err, 1.0 / g / DT))
    for body in sorted({k.rsplit("_", 1)[0] for k in res}):
        if body + "_x" in res and body + "_y" in res:
            gx, ex, _ = res[body + "_x"]
            gy, ey, _ = res[body + "_y"]
            r = gy / gx
            print("%s: Gamma_y/Gamma_x = %.4f +- %.4f"
                  % (body, r, r * math.hypot(ex / gx, ey / gy)))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "analyze":
        analyze()
        sys.exit(0)
    surf, d, nrel, seed0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    with ThreadPoolExecutor(NPROC) as ex:
        for r in ex.map(lambda s: job(surf, d, s), range(seed0, seed0 + nrel)):
            print(r, flush=True)
