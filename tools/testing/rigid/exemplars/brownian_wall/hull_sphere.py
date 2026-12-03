"""Convex triangulation of the data.sphere vertices (exemplar E5).

data.sphere (Pizza.py) splits each quad of a subdivided cube along a
fixed diagonal; four points on a sphere are not coplanar, so 300 of its
1800 edges fold inward (reflex edges).  Flipping each reflex edge to the
other diagonal of its quad, repeated until none is left (Lawson flips),
gives the convex hull of the same 602 points.  Writes data.sphere_hull
and checks it is watertight, consistently oriented and convex.
"""
import numpy as np


def read(fname):
    txt = open(fname).read()
    P = np.array([[float(x) for x in l.split()[1:4]]
                  for l in txt.split("Points")[1].split("Triangles")[0].strip().splitlines()
                  if l.strip()])
    T = [[int(x) - 1 for x in l.split()[1:4]]
         for l in txt.split("Triangles")[1].strip().splitlines() if l.strip()]
    return P, T


def reflex_edges(P, T):
    owner = {}
    for j, t in enumerate(T):
        for k in range(3):
            owner[(t[k], t[(k + 1) % 3])] = j
    out = []
    for (a, b), j in owner.items():
        if a > b:
            continue
        k = owner[(b, a)]
        t1, t2 = T[j], T[k]
        d = [v for v in t2 if v not in (a, b)][0]
        n = np.cross(P[t1[1]] - P[t1[0]], P[t1[2]] - P[t1[0]])
        if (P[d] - P[t1[0]]) @ n > 0:          # d above t1's plane: reflex
            out.append((j, k, a, b))
    return out


def flip(T, j, k, a, b):
    t1, t2 = T[j], T[k]
    # orient t1 = (a,b,c), t2 = (b,a,d)
    while not (t1[0] == a and t1[1] == b):
        if (t1[1], t1[2]) == (a, b) or (t1[2], t1[0]) == (a, b):
            t1 = t1[1:] + t1[:1]
        else:
            a, b = b, a
    c = t1[2]
    d = [v for v in t2 if v not in (a, b)][0]
    T[j] = [c, a, d]
    T[k] = [c, d, b]


P, T = read("data.sphere")
n0 = len(reflex_edges(P, T))
for it in range(100):
    R = reflex_edges(P, T)
    if not R:
        break
    used = set()
    for j, k, a, b in R:
        if j in used or k in used:
            continue
        flip(T, j, k, a, b)
        used |= {j, k}
Tn = np.array(T)
edges = {}
for t in Tn:
    for k in range(3):
        e = (t[k], t[(k + 1) % 3])
        edges[e] = edges.get(e, 0) + 1
assert all(n == 1 and edges.get((b, a)) == 1 for (a, b), n in edges.items())
assert not reflex_edges(P, T)
v0, v1, v2 = P[Tn[:, 0]], P[Tn[:, 1]], P[Tn[:, 2]]
vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6
area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum()
with open("data.sphere_hull", "w") as f:
    f.write("# convex triangulation of the data.sphere points (hull_sphere.py)\n\n")
    f.write("%d points\n%d triangles\n\nPoints\n\n" % (len(P), len(Tn)))
    for i, p in enumerate(P):
        f.write("%d %.15g %.15g %.15g\n" % (i + 1, *p))
    f.write("\nTriangles\n\n")
    for i, t in enumerate(Tn):
        f.write("%d %d %d %d\n" % (i + 1, t[0] + 1, t[1] + 1, t[2] + 1))
print("reflex edges %d -> 0 after %d passes; %d triangles, watertight; "
      "volume/(4pi/3) %.5f, area/(4pi) %.5f"
      % (n0, it, len(Tn), vol / (4 * np.pi / 3), area / (4 * np.pi)))
