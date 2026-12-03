"""Surface mesh of a dumbbell of two fused spheres (exemplar E2a).

  python3 gen_dumbbell.py <D> <LoverD> <ntheta> <nphi> <outfile>

Two spheres of diameter D, centres d = (L/D - 1) D apart on the x axis
(overall length L), fused: each sphere keeps the cap outside the other,
x >= 0 for the sphere at +d/2 and x <= 0 for the one at -d/2.  Each cap
is a latitude-longitude mesh about its own +-x pole with ntheta rings
and nphi points per ring; the last ring of both caps is the same seam
circle x = 0, radius (R^2 - d^2/4)^1/2, so the mesh is watertight.
L/D = 1 gives a sphere (the seam is a great circle).  Triangles are
ordered counter-clockwise seen from outside (outward normals, as SPARTA
requires for a closed body).  The script checks that every edge is
shared by exactly two triangles in opposite directions and prints the
volume and area.
"""
import math, sys
import numpy as np


def dumbbell(D, LoD, ntheta, nphi):
    R = 0.5 * D
    d = (LoD - 1.0) * D
    if d >= 2 * R:
        raise ValueError("spheres do not overlap")
    thc = math.acos(-0.5 * d / R)          # polar angle of the seam
    pts, tris = [], []

    def cap(sign):
        # sign = +1: sphere at +d/2, pole at +x; sign = -1: mirror
        cx = sign * 0.5 * d
        ip = len(pts)
        pts.append((cx + sign * R, 0.0, 0.0))
        rings = []
        for i in range(1, ntheta + 1):
            th = thc * i / ntheta
            ring = []
            for j in range(nphi):
                ph = 2 * math.pi * j / nphi
                if i == ntheta:
                    x = 0.0                # the seam lies exactly on x = 0
                else:
                    x = cx + sign * R * math.cos(th)
                r = R * math.sin(th)
                ring.append((x, r * math.cos(ph), r * math.sin(ph)))
            rings.append(ring)
        return ip, rings

    ip1, rings1 = cap(+1)
    base1 = []
    for ring in rings1:
        base1.append(len(pts))
        pts.extend(ring)
    ip2, rings2 = cap(-1)
    base2 = []
    for ring in rings2[:-1]:               # the seam ring is shared
        base2.append(len(pts))
        pts.extend(ring)
    base2.append(base1[-1])

    def fan_and_bands(ip, base, sign):
        # orientation: with the pole at +x the rings advance in phi
        #   counter-clockwise about +x; flip for the -x cap
        def tri(a, b, c):
            tris.append((a, b, c) if sign > 0 else (a, c, b))
        for j in range(nphi):
            tri(ip, base[0] + j, base[0] + (j + 1) % nphi)
        for i in range(len(base) - 1):
            for j in range(nphi):
                a = base[i] + j
                b = base[i] + (j + 1) % nphi
                c = base[i + 1] + j
                e = base[i + 1] + (j + 1) % nphi
                tri(a, c, e)
                tri(a, e, b)

    fan_and_bands(ip1, base1, +1)
    fan_and_bands(ip2, base2, -1)
    return np.array(pts), np.array(tris)


def check(P, T):
    edges = {}
    for t in T:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            edges[(a, b)] = edges.get((a, b), 0) + 1
    for (a, b), n in edges.items():
        if n != 1 or edges.get((b, a), 0) != 1:
            raise RuntimeError("not watertight at edge %d-%d" % (a, b))
    v0, v1, v2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum()
    if vol <= 0:
        raise RuntimeError("normals point inward (volume %g)" % vol)
    return vol, area


def write(P, T, fname, D, LoD):
    with open(fname, "w") as f:
        f.write("# dumbbell of two fused spheres, D = %g, L/D = %g "
                "(gen_dumbbell.py)\n\n" % (D, LoD))
        f.write("%d points\n%d triangles\n\nPoints\n\n" % (len(P), len(T)))
        for i, p in enumerate(P):
            f.write("%d %.17g %.17g %.17g\n" % (i + 1, p[0], p[1], p[2]))
        f.write("\nTriangles\n\n")
        for i, t in enumerate(T):
            f.write("%d %d %d %d\n" % (i + 1, t[0] + 1, t[1] + 1, t[2] + 1))


if __name__ == "__main__":
    D, LoD = float(sys.argv[1]), float(sys.argv[2])
    nth, nph = int(sys.argv[3]), int(sys.argv[4])
    P, T = dumbbell(D, LoD, nth, nph)
    vol, area = check(P, T)
    R, d = 0.5 * D, (LoD - 1) * D
    h = R - 0.5 * d
    vexact = 2 * (4.0 / 3.0 * math.pi * R ** 3) - 2 * math.pi * h * h * (3 * R - h) / 3.0
    write(P, T, sys.argv[5], D, LoD)
    print("%d points, %d triangles, watertight; volume %.6g (exact %.6g), "
          "area %.6g" % (len(P), len(T), vol, vexact, area))
