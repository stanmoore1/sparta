"""Runs for exemplar E5 (Brownian motion of a free nanosphere).

  python3 run_brownian.py release <fnum> <v0/vth> <nrel> <seed0> [nsteps nout]
      nrel independent releases from the box centre with velocity
      v0 = (v0/vth) * (fnum k T / M)^1/2 along x and no spin; each
      trajectory is saved as rel_<fnum>_<v0>_<seed>.npz
  python3 run_brownian.py wall <fnum> <nruns> <seed0> <nsteps> [nout]
      long equilibrium runs in a smaller box whose six walls push the
      sphere off with elastic springs (rotation frozen, so the wall
      potential is exactly separable); saved as wall_<fnum>_<seed>.npz

Jobs run as independent single-rank SPARTA processes, NPROC at a time.
Environment: SPARTA_EXE (default ../../../../../src/spa_mpi), NPROC (4).

With BROWNIAN_SCALE = s != 1 the runs are similarity-scaled (see
in.brownian): lengths and times x s, number density / s^3, molecular
diameter x s (a scaled species file is written), masses and velocities
unchanged; the saved trajectories are converted back to physical units.
Scaled and unscaled runs must agree; s = 1e5 was needed before SPARTA's
line-triangle inside test was made scale-aware (it used an absolute
tolerance that broke for nm-sized triangles in SI units).
"""
import math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.environ.get("SPARTA_EXE",
                     os.path.join(HERE, "../../../../../src/spa_mpi"))
NPROC = int(os.environ.get("NPROC", "4"))

SCALE = float(os.environ.get("BROWNIAN_SCALE", "1.0"))
KB = 1.380649e-23
T = 300.0
P = 101325.0
NRHO = P / (KB * T)
MAR = 6.63e-26
DHS = 3.657896777921330e-10
LAM = 1.0 / (math.sqrt(2.0) * math.pi * DHS ** 2 * NRHO)   # 68.8 nm
CBAR = math.sqrt(8 * KB * T / (math.pi * MAR))
A = 1.0e-8                     # sphere radius
RHOP = 2000.0                  # particle density
MPHYS = 4.0 / 3.0 * math.pi * A ** 3 * RHOP
# wall contacts (push_potential.py): barrier 30 fnum k T at zero gap
PUSH_CUT = 4.0e-9
PUSH_K30 = 8.51e-4             # for fnum = 10; scales with fnum

COLS = ["step", "np", "ndel", "x", "y", "z", "vx", "vy", "vz",
        "wx", "wy", "wz", "px", "py", "pz"]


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


def job(tag, var, out):
    log = "log." + tag
    cmd = [EXE, "-in", "in.brownian", "-log", log, "-screen", "none"]
    for k, v in var.items():
        cmd += ["-var", k, str(v)]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    path = os.path.join(HERE, log)
    if r.returncode or "Loop time" not in open(path).read():
        return tag + " FAILED"
    d = read_log(path)
    for c in ("x", "y", "z"):
        d[:, COLS.index(c)] /= SCALE
    for c in ("wx", "wy", "wz"):
        d[:, COLS.index(c)] *= SCALE
    for c in ("px", "py", "pz"):            # contact force: x SCALE
        d[:, COLS.index(c)] *= SCALE
    meta = {k: float(v) for k, v in var.items() if k != "spec"}
    meta.update(scale=SCALE, dt_phys=float(var["dt"]) / SCALE,
                L_phys=float(var["L"]) / SCALE, a_phys=A)
    np.savez_compressed(os.path.join(HERE, out),
                        **{c: d[:, i] for i, c in enumerate(COLS)}, **meta)
    os.remove(path)
    return tag + " done, deleted %d" % d[-1, 2]


def common(fnum):
    """Body mass and the scaled timestep; physical dt is 21.5 ps at
    fnum > 5 (the body then moves 10x faster) and 43 ps otherwise."""
    m = MPHYS / fnum
    dt = (2.15e-11 if fnum > 5 else 4.3e-11) * SCALE
    return m, dt


def species():
    """Hard-sphere argon, diameter scaled by SCALE."""
    if SCALE == 1.0:
        return "ar.hs"
    f = "ar_s%g.hs" % SCALE
    w = [l for l in open(os.path.join(HERE, "ar.hs"))
         if l.strip() and not l.startswith("#")][0].split()
    with open(os.path.join(HERE, f), "w") as o:
        o.write("# ar.hs with the diameter scaled by %g\n" % SCALE)
        o.write("%s %.15e %s %s %s\n" % (w[0], float(w[1]) * SCALE, w[2],
                                         w[3], w[4]))
    return f


def scaled(L, ncell):
    """Variables common to every run, in scaled units."""
    return {"L": "%.6e" % (L * SCALE), "ncell": ncell,
            "nrho": "%.6e" % (NRHO / SCALE ** 3), "T": T,
            "a": "%.6e" % (A * SCALE), "spec": species()}


def release(fnum, v0r, nrel, seed0, nsteps=None, nout=1):
    m, dt = common(fnum)
    vth = math.sqrt(fnum * KB * T / m)
    tau = m / (4.0 / 3.0 * math.pi * A * A * NRHO * MAR * CBAR
               * (1 + math.pi / 8))                     # Epstein estimate
    if nsteps is None:
        nsteps = int(10 * tau * SCALE / dt)
    var0 = dict(scaled(6 * LAM, 18), fnum=fnum, M="%.6e" % m, dt=dt,
                v0="%.6e" % (v0r * vth), nsteps=nsteps, nout=nout,
                push=0, Ifac=1.0)
    jobs = []
    for s in range(seed0, seed0 + nrel):
        tag = "rel_%g_%g_%d" % (fnum, v0r, s)
        var = dict(var0, seed=s)
        jobs.append((tag, var, tag + ".npz"))
    run_all(jobs)


def wall(fnum, nruns, seed0, nsteps, nout=5):
    m, dt = common(fnum)
    var0 = dict(scaled(4 * LAM, 12), fnum=fnum, M="%.6e" % m, dt=dt, v0=0.0,
                nsteps=nsteps, nout=nout, push=1, Ifac=1.0e6,
                k="%.6e" % (PUSH_K30 * fnum / 10.0 / SCALE ** 2),
                cutoff="%.6e" % (PUSH_CUT * SCALE))
    jobs = []
    for s in range(seed0, seed0 + nruns):
        tag = "wall_%g_%d" % (fnum, s)
        jobs.append((tag, dict(var0, seed=s), tag + ".npz"))
    run_all(jobs)


def run_all(jobs):
    with ThreadPoolExecutor(NPROC) as ex:
        for r in ex.map(lambda j: job(*j), jobs):
            print(r, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    a = sys.argv[2:]
    if mode == "release":
        release(float(a[0]), float(a[1]), int(a[2]), int(a[3]),
                int(a[4]) if len(a) > 4 else None,
                int(a[5]) if len(a) > 5 else 1)
    elif mode == "wall":
        wall(float(a[0]), int(a[1]), int(a[2]), int(a[3]),
             int(a[4]) if len(a) > 4 else 5)
