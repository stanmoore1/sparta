"""Replicate free run: the same wall speed and plate as stage 2's free
run, another seed.   python3 replicate.py <Kn> <map V|H> <seed>"""
import json, os, sys
import run_plate_array as r

EXE = os.environ.get("SPARTA_EXE", "spa_mpi")
MPI = os.environ.get("SPARTA_MPI", "mpirun -np 4")
kn, mp, seed = float(sys.argv[1]), sys.argv[2], int(sys.argv[3])
tag = "%g%s" % (kn, mp)
x = json.load(open("stage2_%s.json" % tag))
p = r.params(kn, mp, x["ppc"])
uw = x["free"]["uw"]
kpush = p["fnum"] * r.KB * r.T0 / (8 * (2.0e-5) ** 2)
r.run(EXE, MPI, kn, mp, 1, uw, 0.5 * uw, x["navg"], 10, seed, ppc=x["ppc"],
      tag="free%d_%s" % (seed, tag),
      extra={"nskip": x["skip"], "kpush": "%.6e" % kpush})
print("replicate done", tag, seed, flush=True)
