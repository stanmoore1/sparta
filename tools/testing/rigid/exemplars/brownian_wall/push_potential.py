"""Wall potential of the push-off contacts for the scaled sphere mesh.

U(h) = sum over triangle corner points within cutoff of the wall of
1/2 k (cutoff - d)^2, for the sphere in its initial orientation (the wall
runs freeze rotation), as a function of the gap h = zc - a - zwall
between the ideal sphere and the wall.  Prints k and cutoff for a target
thermal penetration and barrier, and writes the potential table."""
import sys, numpy as np
KB = 1.380649e-23

def corners(fname, a):
    txt = open(fname).read()
    pts = txt.split("Points")[1].split("Triangles")[0].strip().splitlines()
    P = np.array([[float(x) for x in l.split()[1:4]] for l in pts if l.strip()])
    tri = txt.split("Triangles")[1].strip().splitlines()
    T = np.array([[int(x) - 1 for x in l.split()[1:4]] for l in tri if l.strip()])
    return a * P[T.ravel()]          # every corner of every triangle

def potential(C, h, a, k, cut, axis=2, sign=-1):
    # wall below the sphere along axis (sign -1) or above (sign +1)
    d = h + a + sign * C[:, axis]    # distance of each corner to the wall
    dl = np.clip(cut - d, 0, None)
    return 0.5 * k * (dl ** 2).sum()

if __name__ == "__main__":
    a, fnum, T = 1.0e-8, 10.0, 300.0
    kT = fnum * KB * T
    C = corners("data.sphere_hull", a)
    print("lowest corner below centre: %.4e (a = %.1e)" % (-C[:, 2].min(), a))
    for cut in (3e-9, 4e-9, 5e-9, 6e-9):
        # choose k so the barrier at h = 0 is 30 kT_eff
        u0 = potential(C, 0.0, a, 1.0, cut)
        k = 30 * kT / u0
        hs = np.linspace(-1e-9, cut, 401)
        U = np.array([potential(C, h, a, k, cut) for h in hs]) / kT
        hpen = hs[np.argmin(abs(U - 1.0))]          # U = kT_eff
        print("cutoff %.0f nm: k %.3g N/m, U(h=0) 30 kT, U = 1 kT at h = %.2f nm, "
              "penetration %.2f nm, U(h=-1nm) %.0f kT" % (cut * 1e9, k, hpen * 1e9,
              (cut - a + (-C[:, 2].min()) - hpen) * 1e9, U[0]))
