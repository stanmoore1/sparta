"""Stage 1: Kn convention of the hard-sphere DSMC in Taguchi & Aoki,
Table II: mass flow past a fixed array (vw = 0), T1/T0 = 2, H/D = L/D = 4.
DSMC values (x100): Kn 0.5 -> 6.35, Kn 1 -> 4.98, Kn 0.2 -> 6.90."""
import json, math, os, sys
import numpy as np
import run_plate_array as r

EXE = os.environ.get("SPARTA_EXE", "spa_mpi")
MPI = os.environ.get("SPARTA_MPI", "mpirun -np 4")
out = {}
for mp in ("V", "H"):
    p, s = r.run(EXE, MPI, 0.5, mp, 0, 0.0, 0.0, 30000, 10, 101,
                 tag="s1_%s" % mp)
    vx = np.array(s["f_fa[3]"])[300:]          # discard 3000 steps
    b = np.array([c.mean() for c in np.array_split(vx, 40)])
    mf = 4.0 * vx.mean() / r.C2 * 100
    err = 4.0 * b.std(ddof=1) / math.sqrt(40) / r.C2 * 100
    fx = np.array(s["f_fa[1]"])[300:]
    out[mp] = {"Mf_x100": mf, "err": err, "lhs_over_D": p["lhs"] / r.D,
               "Fx_mean": float(fx.mean())}
    print(mp, out[mp], flush=True)
json.dump(out, open("stage1.json", "w"), indent=1)
