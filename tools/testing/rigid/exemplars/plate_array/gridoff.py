"""Grid-alignment test: a fixed-array run at the free array's terminal
speed (as stage 3) with the plate shifted along x by a fraction of a cell.
In the fixed runs the plate straddles a cell face; the free plate drifts
across cells.   python3 gridoff.py <Kn> <map V|H> <fraction of a cell>"""
import json, os, subprocess, sys
import numpy as np
import run_plate_array as r

EXE = os.environ.get("SPARTA_EXE", "spa_mpi")
MPI = os.environ.get("SPARTA_MPI", "mpirun -np 4")
kn, mp, frac = float(sys.argv[1]), sys.argv[2], float(sys.argv[3])
tag = "%g%s" % (kn, mp)
x = json.load(open("stage2_%s.json" % tag))
p = r.params(kn, mp, x["ppc"])
vw = x["free"]["v"]
v = {"seed": 305, "nrho": "%.10e" % p["nrho"], "fnum": "%.10e" % p["fnum"],
     "ncell": p["ncell"], "dt": "%.10e" % p["dt"], "uw": "%.10e" % vw,
     "vs": "%.10e" % (0.5 * vw), "T1": "%.10e" % (2.0 * r.T0),
     "M": "%.10e" % p["M"], "nsteps": x["skip"] + x["navg"], "nout": 10,
     "xoff": "%.10e" % (frac * p["h"])}
args = sum([["-var", k, str(q)] for k, q in v.items()], [])
log = "log.gridoff%g_%s" % (frac, tag)
subprocess.check_call(MPI.split() + [EXE, "-in", "in.plate_array.fixed",
                      "-log", log, "-screen", "none"] + args)
s = r.read_stats(log)
p0 = p["nrho"] * r.KB * r.T0
F = np.array(s["f_fa[1]"])[x["skip"] // 10:] / (p0 * r.D)
b = np.array([c.mean() for c in np.array_split(F, 40)])
print("gridoff", tag, frac, vw, F.mean(), b.std(ddof=1) / np.sqrt(40), flush=True)
