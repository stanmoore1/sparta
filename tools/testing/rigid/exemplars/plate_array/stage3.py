"""Stage 3: one more fixed-array run with the walls at the free array's
terminal speed v*_free.  If the free and fixed calculations agree, the
mean force on the fixed plate there vanishes; the run also adds a point
to the zero-force fit.   python3 stage3.py <Kn> <map V|H>"""
import json, os, sys
import numpy as np
import run_plate_array as r

EXE = os.environ.get("SPARTA_EXE", "spa_mpi")
MPI = os.environ.get("SPARTA_MPI", "mpirun -np 4")
kn, mp = float(sys.argv[1]), sys.argv[2]
tag = "%g%s" % (kn, mp)
x = json.load(open("stage2_%s.json" % tag))
vw = x["free"]["v"]
p_, s = r.run(EXE, MPI, kn, mp, 0, vw, 0.5 * vw, x["skip"] + x["navg"], 10,
              304, ppc=x["ppc"], tag="fixed3_" + tag)
p0 = x["params"]["nrho"] * r.KB * r.T0
F = np.array(s["f_fa[1]"])[x["skip"] // 10:] / (p0 * r.D)
b = np.array([c.mean() for c in np.array_split(F, 40)])
print("stage3", tag, vw, F.mean(), b.std(ddof=1) / np.sqrt(40), flush=True)
