#!/usr/bin/env python3
"""Driver for the step 0a pilot (plate array after Taguchi & Aoki 2015).

Sets the gas density, grid, timestep, particle weight and plate mass
from the Knudsen number and its definition, runs SPARTA, and returns the
stats columns.

Kn definitions ("map"):
  V: Kn = l0/D with l0 = (3/sqrt(pi)) mu0 (2 R T0)^(1/2) / p0, the ES-BGK
     mean free path of Taguchi & Aoki at the viscosity of the gas
     (their l0 = (2/sqrt(pi)) (2RT0)^(1/2)/(Ac rho), mu0 = p0/((1-nu) Ac rho),
     nu = -1/2)
  H: Kn = l_HS/D with l_HS = 1/(sqrt(2) pi d^2 n), the hard-sphere mean
     free path
"""

import math
import os
import subprocess
import sys

KB = 1.380649e-23
M_AR = 6.63e-26
D_HS = 3.657896777921330e-10        # ar.hs
T0 = 273.15
D = 1.0e-3                          # plate width
LBOX = 4.0e-3                       # H = L = 4D
MU0 = 1.016034 * 5.0 / 16.0 * math.sqrt(math.pi * M_AR * KB * T0) / \
    (math.pi * D_HS ** 2)
C2 = math.sqrt(2.0 * KB * T0 / M_AR)          # (2 R T0)^(1/2)
CBAR = math.sqrt(8.0 * KB * T0 / (math.pi * M_AR))


def params(kn, mapping, ppc=15, tau_steps=1000):
    if mapping == "V":
        p0 = 3.0 / math.sqrt(math.pi) * MU0 * C2 / (kn * D)
        n = p0 / (KB * T0)
    else:
        n = 1.0 / (math.sqrt(2.0) * math.pi * D_HS ** 2 * kn * D)
    lhs = 1.0 / (math.sqrt(2.0) * math.pi * D_HS ** 2 * n)
    h = min(lhs / 3.0, D / 20.0)
    ncell = int(math.ceil(LBOX / h))
    h = LBOX / ncell
    npart = ppc * ncell ** 2
    fnum = n * LBOX ** 2 / npart
    dt = min(0.25 * lhs / CBAR, 0.5 * h / CBAR)
    rho = n * M_AR
    nu = MU0 / rho
    t_e = LBOX ** 2 / (math.pi ** 2 * nu)        # slowest shear mode
    # friction of the array relative to the walls: Taguchi & Aoki's Fig. 2
    #   gives dF/dv of order p0 D/(2RT0)^(1/2); half of it, so the
    #   plate's response time is at most about tau_steps
    p0 = n * KB * T0
    zeta = 0.5 * p0 * D / C2
    mass = zeta * tau_steps * dt
    return dict(nrho=n, fnum=fnum, ncell=ncell, dt=dt, lhs=lhs, h=h,
                npart=npart, M=mass, efold_steps=t_e / dt,
                brown=math.sqrt(fnum * KB * T0 / mass))


def run(exe, mpi, kn, mapping, free, uw, vs, nsteps, nout, seed,
        tratio=2.0, ppc=15, tag=None, workdir=".", extra=None):
    """free = 1: in.plate_array.free (extra: ph1, ph2, nc, nrep, kpush,
    trest); free = 0: in.plate_array.fixed."""
    p = params(kn, mapping, ppc)
    v = {"seed": seed, "nrho": "%.10e" % p["nrho"],
         "fnum": "%.10e" % p["fnum"], "ncell": p["ncell"],
         "dt": "%.10e" % p["dt"], "uw": "%.10e" % uw, "vs": "%.10e" % vs,
         "T1": "%.10e" % (tratio * T0), "M": "%.10e" % p["M"],
         "nsteps": nsteps, "nout": nout}
    v.update(extra or {})
    args = []
    for k, x in v.items():
        args += ["-var", k, str(x)]
    log = os.path.join(workdir, "log.%s" % (tag or "run"))
    deck = "in.plate_array.free" if free else "in.plate_array.fixed"
    cmd = mpi.split() + [exe, "-in", deck, "-log", log,
                         "-screen", "none"] + args
    rc = subprocess.call(cmd, cwd=workdir)
    if rc:
        raise RuntimeError("SPARTA failed: %s" % log)
    return p, read_stats(log)


def read_all(log):
    """All stats blocks of a SPARTA log, concatenated (repeated steps at
    the joins dropped), and the printed UW1/UW2 values."""
    out, cols, uw = {}, None, {}
    for line in open(log):
        w = line.split()
        if len(w) == 2 and w[0] in ("UW1", "UW2"):
            uw[w[0]] = float(w[1])
        if w and w[0] == "Step":
            cols = w
            for c in cols:
                out.setdefault(c, [])
            continue
        if cols is None:
            continue
        try:
            vals = [float(x) for x in w]
        except ValueError:
            vals = None
        if vals is not None and len(vals) == len(cols):
            if out["Step"] and vals[0] <= out["Step"][-1]:
                continue
            for c, x in zip(cols, vals):
                out[c].append(x)
        else:
            cols = None
    return out, uw


def read_stats(log):
    """Columns of the last stats block in a SPARTA log."""
    best, cols, rows = {}, None, []
    for line in open(log):
        w = line.split()
        if w and w[0] == "Step":
            cols, rows = w, []
            continue
        if cols is None:
            continue
        try:
            vals = [float(x) for x in w]
        except ValueError:
            vals = None
        if vals is not None and len(vals) == len(cols):
            rows.append(vals)
        else:
            if rows:
                best = {c: [r[k] for r in rows] for k, c in enumerate(cols)}
            cols, rows = None, []
    if cols and rows:
        best = {c: [r[k] for r in rows] for k, c in enumerate(cols)}
    return best


if __name__ == "__main__":
    for kn in (0.5, 0.2, 0.1):
        for mp in ("V", "H"):
            p = params(kn, mp)
            print(kn, mp, {k: ("%.3g" % x) for k, x in p.items()})
