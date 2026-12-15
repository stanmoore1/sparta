/* ----------------------------------------------------------------------
   SPARTA - Stochastic PArallel Rarefied-gas Time-accurate Analyzer
   http://sparta.github.io
   Steve Plimpton, sjplimp@gmail.com, Michael Gallis, magalli@sandia.gov
   Sandia National Laboratories

   Copyright (2014) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level SPARTA directory.
------------------------------------------------------------------------- */

#include "math_extra_kokkos.h"

// tolerances of the geometry tests, which work in KK_POS_FLOAT
// the double values are those of the non-KOKKOS Geometry and Update code,
//   tuned to double precision round-off; for single precision positions
//   (KOKKOS_PREC=single) EPSTIME is larger to exceed the round-off of times
//   of order a timestep, and EPSSQ is replaced by epssq(), see below

#define EPSSQ 1.0e-16
#define EPSSQNEG -1.0e-16
#define EPSSELF 1.0e-6
#define EPSTIME kk_eps<KK_POS_FLOAT>(1.0e-16,1.0e-13)

enum{OUTSIDE,INSIDE,ONSURF2OUT,ONSURF2IN};    // same as Update

namespace GeometryKokkos {

// the quadratic equations of the axisymmetric crossings below subtract
//   nearly equal squares of coordinates (b*b - a*c); in single precision
//   that round-off can push a crossing time past the end of the move and
//   the particle passes through the surface, so they are solved in double
//   (a no-op in double; in mixed precision it also forms the velocity
//   products in double, since velocities are float there)

typedef double axi_float;  // KK_DOUBLE: cancellation in the axisymmetric quadratics

/* ----------------------------------------------------------------------
   tolerance of the point-in-line and point-in-triangle tests below, which
     compare a dot product of two length vectors of the element with 0
   EPSSQ is an absolute value, tuned for double precision round-off
   for single precision positions the round-off of the dot product scales
     with the element size and with the magnitude of its coordinates, so
     the tolerance is made relative to them
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT epssq(const KK_POS_FLOAT *edge, const KK_POS_FLOAT *v0)
{
  if constexpr (std::is_same_v<KK_POS_FLOAT,float>) {
    const KK_POS_FLOAT len = Kokkos::sqrt(MathExtraKokkos::lensq3(edge));
    KK_POS_FLOAT scale = len;
    for (int i = 0; i < 3; i++) scale = MAX(scale,Kokkos::fabs(v0[i]));
    return static_cast<KK_POS_FLOAT>(1.0e-6) * len * scale;
  } else return static_cast<KK_POS_FLOAT>(static_cast<double>(EPSSQ));  // KK_DOUBLE: double tolerance
}

/* ----------------------------------------------------------------------
   determine which side of plane the point x,y,z is on
   plane is defined by vertex pt v and unit normal vec
   return -1,0,1 for below,on,above plane
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int whichside(KK_POS_FLOAT *v, KK_POS_FLOAT *norm, KK_POS_FLOAT x, KK_POS_FLOAT y, KK_POS_FLOAT z)
{
  KK_POS_FLOAT vec[3];
  vec[0] = x - v[0];
  vec[1] = y - v[1];
  vec[2] = z - v[2];

  KK_POS_FLOAT dotproduct = MathExtraKokkos::dot3(norm,vec);
  if (dotproduct < static_cast<KK_POS_FLOAT>(0.0)) return -1;
  else if (dotproduct > static_cast<KK_POS_FLOAT>(0.0)) return 1;
  else return 0;
};

/* ----------------------------------------------------------------------
   detect intersection between a directed line segment A and line segment B
   intersection is defined as any A pt (including end pts)
     in common with any B pt (interior,vertex)
   one exception is if both A end pts are on infinite line B,
     then is NOT an intersection
   start,stop = end points of directed line segment A
     A must have non-zero length
   v0,v1 = 2 vertices of line segment B
   norm = unit vector normal to line segment B
     pointing OUTSIDE via right-hand rule
   return TRUE if there is an intersection, else FALSE
   if TRUE also return:
     point = pt of intersection
     param = intersection pt is this fraction along line A (0-1 inclusive)
     side = side of B that was hit = OUTSIDE,INSIDE,ONSURF2OUT,ONSURF2IN
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
bool line_line_intersect(KK_POS_FLOAT *start, KK_POS_FLOAT *stop,
                         KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *norm,
                         KK_POS_FLOAT *point, KK_POS_FLOAT &param, int &side, int id=0)
{
  (void)id;
  KK_POS_FLOAT vec[3],start2stop[3],edge[3],pvec[3];

  // if start,stop are on same side of line B, no intersection
  // if start,stop are both on infinite line B, no intersection

  MathExtraKokkos::sub3(start,v0,vec);
  KK_POS_FLOAT dotstart = MathExtraKokkos::dot3(norm,vec);
  MathExtraKokkos::sub3(stop,v0,vec);
  KK_POS_FLOAT dotstop = MathExtraKokkos::dot3(norm,vec);

  if (dotstart < static_cast<KK_POS_FLOAT>(0.0) && dotstop < static_cast<KK_POS_FLOAT>(0.0)) return false;
  if (dotstart > static_cast<KK_POS_FLOAT>(0.0) && dotstop > static_cast<KK_POS_FLOAT>(0.0)) return false;
  if (dotstart == static_cast<KK_POS_FLOAT>(0.0) && dotstop == static_cast<KK_POS_FLOAT>(0.0)) return false;

  // param = parametric distance from start to stop
  //   at which line B is intersected
  // param = must be 0.0 to 1.0 inclusive, else no intersection

  MathExtraKokkos::sub3(v0,start,vec);
  MathExtraKokkos::sub3(stop,start,start2stop);
  param = MathExtraKokkos::dot3(norm,vec) / MathExtraKokkos::dot3(norm,start2stop);

  if (param < static_cast<KK_POS_FLOAT>(0.0) || param > static_cast<KK_POS_FLOAT>(1.0)) return false;

  // point = intersection pt with line B

  point[0] = start[0] + param * start2stop[0];
  point[1] = start[1] + param * start2stop[1];
  point[2] = 0.0;

  // test if intersection pt is inside line B
  // edge = line B vector from v0 to v1
  // pvec = vector from either line B vertex to intersection point
  // if dot product of edge with pvec < or > 0.0 for each pvec,
  //   intersection point is outside line B
  // use EPSSQ and EPSSQNEG instead of 0.0 for following case:
  //   intersection pt is on line end pt where 2 lines come together
  //   want it to detect collision with at least one of lines
  //   point can be epsilon away from end pt
  //   this leads to pvec being epsilon vec in opposite dirs for 2 lines
  //   this can lead to dot3() being negative espilon^2 for both lines,
  //     depending on direction of 2 lines
  //   thus this can lead to no collision with either line
  //   typical observed dot values were 1.0e-18, so use EPSSQ = 1.0e-16

  MathExtraKokkos::sub3(v1,v0,edge);
  MathExtraKokkos::sub3(point,v0,pvec);
  if (MathExtraKokkos::dot3(edge,pvec) < -epssq(edge,v0)) return false;
  MathExtraKokkos::sub3(point,v1,pvec);
  if (MathExtraKokkos::dot3(edge,pvec) > epssq(edge,v0)) return false;

  // there is a valid intersection with line B
  // set side to ONSUFR, OUTSIDE, or INSIDE
  // if start point is inside or outside then side = same
  // if particle started on line B, side = ONSURF OUT/IN based on dotstop

  if (dotstart < static_cast<KK_POS_FLOAT>(0.0)) side = INSIDE;
  else if (dotstart > static_cast<KK_POS_FLOAT>(0.0)) side = OUTSIDE;
  else if (dotstop > static_cast<KK_POS_FLOAT>(0.0)) side = ONSURF2OUT;
  else side = ONSURF2IN;

  return true;
};

/* ----------------------------------------------------------------------
   check for axisymmetric move crossing horizontal line in (x,r) space
     not line segment but infinite horizontal line
   called from Update for cell boundary
     just uses first collision, must be within tdelta
     can be called when particle is moving into cell from boundary
     is not called when particle is moving out of cell from boundary (PEXIT)
   called from axi_line_intersect() for special case of horizontal surf
     uses one or two collisions, it will discard collisions outside segment
   horizontal line is at yhoriz
   move starting at x with v for tdelta
   return 1 if crosses with 0.0 <= t <= tdelta
   if crosses, also return nc, t1, t2 (can be two collisions)
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
bool axi_horizontal_line(KK_POS_FLOAT tdelta, KK_POS_FLOAT *x, KK_FLOAT *v,
                         KK_POS_FLOAT yhoriz, int &nc, axi_float &t1, axi_float &t2)
{
  const axi_float x1 = static_cast<axi_float>(x[1]), yh = static_cast<axi_float>(yhoriz);
  const axi_float vy = static_cast<axi_float>(v[1]), vz = static_cast<axi_float>(v[2]);
  const axi_float tdelta_a = static_cast<axi_float>(tdelta);
  const axi_float epstime_a = static_cast<axi_float>(EPSTIME);
  axi_float a = vy*vy + vz*vz;
  if (a == static_cast<axi_float>(0.0)) return false;
  axi_float b = -vy*x1;
  axi_float arg = yh*yh*a - vz*vz*x1*x1;
  if (arg < static_cast<axi_float>(0.0)) return false;
  axi_float sarg = Kokkos::sqrt(arg);
  axi_float c = x1*x1 - yh*yh;

  nc = 2;
  axi_float tone, ttwo;
  if (b > static_cast<axi_float>(0.0)) {
    ttwo = (b + sarg) / a;
    tone = c / (b + sarg);
  } else if (b < static_cast<axi_float>(0.0)) {
    tone = (b - sarg) / a;
    ttwo = c / (b - sarg);
  } else {
    tone = -sarg / a;
    ttwo = sarg / a;
  }
  t1 = MIN(tone,ttwo);
  t2 = MAX(tone,ttwo);

  // if particle starts on line,
  // discard crossing at time = 0.0 or +/- epsilon (due to round-off)
  // due to cell crossing or selfflag in axi_line_intersect() caller

  if (x[1] == yhoriz) {
    if (Kokkos::fabs(t1) < Kokkos::fabs(t2)) t1 = t2;
    nc = 1;
  }

  // check for roundoff issue which can occur when
  //  axisym surf is nearly exactly on grid cell edge
  // round-off in solution to quadratic equation
  //   can cause t1 or t2 to be EPSTIME greater than tdelta and miss collision
  // force a collision in this special case by setting t1/t2 = tdelta

  if (t1 > tdelta_a && (t1-tdelta_a) < epstime_a && tdelta > static_cast<KK_POS_FLOAT>(0.0))
    t1 = tdelta_a;
  else if (t2 > tdelta_a && (t2-tdelta_a) < epstime_a && tdelta > static_cast<KK_POS_FLOAT>(0.0))
    t2 = tdelta_a;

  // require first collision time >= 0.0 and <= tdelta

  if (t1 < 0.0 || t1 > tdelta_a) {
    if (nc == 1) return false;
    t1 = t2;
    if (t1 < 0.0 || t1 > tdelta_a) return false;
    nc = 1;
  }

  return true;
};

/* ----------------------------------------------------------------------
   check for axisymmetric move crossing line segment in (x,r) space
   line segment from v1 to v2 in axisymmetry plane
   3d move starting at x with v for tdelta
   outface = exit face if particle hits no surface
     used for special case test if vertical/horiz line segment is on exit face
   solve quadratic eq to determine if curved trajectory intersects line seg
     equivalent to straight trajectory intersecting cylindrical surf
   can intersect infinite line 0,1,2 times
     true intersection is at earliest positive time within line segment,
     if all 3 conditions do not hold for 1st collision, can be 2nd collision
   return 1 if yes, 0 if no
   if yes, also return:
     param = fraction of tdelta at collision pt
     xc = x,y position of collision pt in axisymmetry plane
     vc = vy,vz velocity at collision pt in axisymmetry plane
     side = side of line that was hit = OUTSIDE,INSIDE,ONSURF2OUT,ONSURF2IN
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
bool axi_line_intersect(KK_POS_FLOAT tdelta, KK_POS_FLOAT *x, KK_FLOAT *v,
                        int outface, KK_POS_FLOAT *lo, KK_POS_FLOAT *hi,
                        KK_POS_FLOAT *v1, KK_POS_FLOAT *v2, KK_POS_FLOAT *norm, int selfflag,
                        KK_POS_FLOAT *xc, KK_FLOAT *vc, KK_POS_FLOAT &param, int &side)
{
  // compute nc = # of collisions with infinite line
  // if 0, return false
  // if 1, set t1
  // if 2, set t1 and t2 with t1 < t2

  int nc;
  axi_float t1,t2;
  const axi_float tdelta_a = static_cast<axi_float>(tdelta);
  const axi_float epstime_a = static_cast<axi_float>(EPSTIME);

  // vertical line segment
  // no collision if starting on surface

  if (v1[0] == v2[0]) {
    nc = 1;
    if (outface == 0 && v1[0] == lo[0]) t1 = tdelta_a;
    else if (outface == 1 && v1[0] == hi[0]) t1 = tdelta_a;
    else {
      if (static_cast<KK_POS_FLOAT>(v[0]) == static_cast<KK_POS_FLOAT>(0.0)) return false;
      t1 = (static_cast<axi_float>(v1[0]) - static_cast<axi_float>(x[0])) / static_cast<axi_float>(v[0]);
      if (selfflag && t1 == 0.0) return false;
    }

  // horizontal line segment
  // axi_horizontal_line() discards selfflag crossing

  } else if (v1[1] == v2[1]) {
    if (outface == 2 && v1[1] == lo[1]) {
      nc = 1;
      t1 = tdelta_a;
    } else if (outface == 3 && v1[1] == hi[1]) {
      nc = 1;
      t1 = tdelta_a;
    } else {
      if (!axi_horizontal_line(tdelta,x,v,v1[1],nc,t1,t2)) return false;
    }

  // general line segment

  } else {
    const axi_float x0 = static_cast<axi_float>(x[0]), x1 = static_cast<axi_float>(x[1]);
    const axi_float vx = static_cast<axi_float>(v[0]);
    const axi_float vy = static_cast<axi_float>(v[1]), vz = static_cast<axi_float>(v[2]);
    axi_float x21 = static_cast<axi_float>(v2[0]) - static_cast<axi_float>(v1[0]);
    axi_float y21 = static_cast<axi_float>(v2[1]) - static_cast<axi_float>(v1[1]);
    axi_float x21sq = x21*x21;
    axi_float y21sq = y21*y21;
    axi_float dconst = x21*static_cast<axi_float>(v1[1]) - y21*static_cast<axi_float>(v1[0]);

    axi_float a = x21sq*(vy*vy + vz*vz) - y21sq*vx*vx;
    axi_float b = x21sq*x1*vy - y21sq*x0*vx - y21*vx*dconst;
    axi_float c = x21sq*x1*x1 - y21sq*x0*x0 -
      static_cast<axi_float>(2.0)*y21*x0*dconst - dconst*dconst;

    // a = 0.0: equation is linear with a single root
    // if selfflag, particle starts on the line and that root is the
    //   self-crossing at time = 0.0, which the nc == 2 test below cannot
    //   discard, so there is no collision

    if (a == static_cast<axi_float>(0.0)) {
      if (b == static_cast<axi_float>(0.0)) return false;
      if (selfflag) return false;
      nc = 1;
      t1 = t2 = -static_cast<axi_float>(0.5) * c / b;
    } else {
      axi_float arg = b*b - a*c;
      if (arg < static_cast<axi_float>(0.0)) return false;
      axi_float sarg = Kokkos::sqrt(arg);
      nc = 2;
      axi_float tone, ttwo;
      if (b > static_cast<axi_float>(0.0)) {
        tone = (-b - sarg) / a;
        ttwo = c / (-b - sarg);
      } else if (b < static_cast<axi_float>(0.0)) {
        tone = c / (-b + sarg);
        ttwo = (-b + sarg) / a;
      } else {
        tone = -sarg / a;
        ttwo = sarg / a;
      }
      t1 = MIN(tone,ttwo);
      t2 = MAX(tone,ttwo);
    }
  }

  // if selfflag, particle starts on surf line segment
  // discard crossing at time = 0.0 or +/- epsilon (due to round-off)
  // nc=2 test b/c horizontal line has already discarded this collision pt

  if (selfflag && nc == 2) {
    if (Kokkos::fabs(t1) < Kokkos::fabs(t2)) t1 = t2;
    nc = 1;
  }

  // loop over 1 or 2 possible collision times

  while (1) {

    // check for roundoff issue which can occur when
    //  axisym surf is nearly exactly on grid cell edge
    // round-off in solution to quadratic equation
    //   can cause t1 to be EPSTIME greater than tdelta and miss collision
    // force a collision in this special case by setting t1 = tdelta

    if (t1 > tdelta_a && (t1-tdelta_a) < epstime_a && tdelta > static_cast<KK_POS_FLOAT>(0.0))
      t1 = tdelta_a;

    // test for collision time >= 0.0 and <= tdelta

    if (t1 > tdelta_a) return false;
    if (t1 < 0.0) {
      if (nc == 1) return false;
      t1 = t2;
      nc--;
      continue;
    }

    // NOTE: now doing this test above while loop, to avoid use of EPSSELF
    // if selfflag, discard a collision near time = 0.0
    // since is just a collision due to start on same surf just collided with
    // reset selfflag = 0, so only do this for at most one of two collisions
    // EPSSELF = 1.0e-6 seems to work, or 1.0e-4 and 1.0e-2
    //           1.0e-8 does not unless push collision point to surf (below)

    /*
    if (selfflag && t1/tdelta < EPSSELF) {
      if (nc == 1) return false;
      selfflag = 0;
      t1 = t2;
      nc--;
      continue;
    }
    */

    // set xc[0,1] and vc[1,2] to values in axisymmetric plane
    // if vertical or horizontal surf, insure xc is on it

    xc[0] = static_cast<KK_POS_FLOAT>(static_cast<axi_float>(x[0]) + t1*static_cast<axi_float>(v[0]));
    if (v1[0] == v2[0]) xc[0] = v1[0];
    const axi_float ynew = static_cast<axi_float>(x[1]) + t1*static_cast<axi_float>(v[1]);
    const axi_float znew = static_cast<axi_float>(x[2]) + t1*static_cast<axi_float>(v[2]);
    axi_float rc = Kokkos::sqrt(ynew*ynew + znew*znew);
    if (v1[1] == v2[1]) rc = static_cast<axi_float>(v1[1]);
    xc[1] = static_cast<KK_POS_FLOAT>(rc);
    xc[2] = 0.0;

    vc[0] = v[0];
    if (rc > static_cast<axi_float>(0.0)) {
      const axi_float rn = ynew / rc;
      const axi_float wn = znew / rc;
      const axi_float vy = static_cast<axi_float>(v[1]), vz = static_cast<axi_float>(v[2]);
      vc[1] = static_cast<KK_FLOAT>(vy*rn + vz*wn);
      vc[2] = static_cast<KK_FLOAT>(-vy*wn + vz*rn);
    } else {
      vc[1] = v[1];
      vc[2] = v[2];
    }

    // test that xc is within line segment bounds
    // y-test for vertical line, else x-test

    bool within = true;
    if (v1[0] == v2[0]) {
      if (v1[1] < v2[1]) {
        if (xc[1] < v1[1] || xc[1] > v2[1]) within = false;
      } else {
        if (xc[1] < v2[1] || xc[1] > v1[1]) within = false;
      }
    } else if (v1[0] < v2[0]) {
      if (xc[0] < v1[0] || xc[0] > v2[0]) within = false;
    } else {
      if (xc[0] < v2[0] || xc[0] > v1[0]) within = false;
    }

    if (within) break;
    if (nc == 1) return false;
    t1 = t2;
    nc--;
  }

  // could push collision point onto line segment
  // so that selfflag test above could use smaller EPS
  // could do this with projection operation instead

  /*
  double vec[3];
  MathExtraKokkos::sub3(v2,v1,vec);
  double lenbig = MathExtraKokkos::len3(vec);
  MathExtraKokkos::sub3(xc,v1,vec);
  double lensmall = MathExtraKokkos::len3(vec);
  double ratio = lensmall/lenbig;
  xc[0] = v1[0] + ratio*(v2[0]-v1[0]);
  xc[1] = v1[1] + ratio*(v2[1]-v1[1]);
  */

  // there is a valid intersection with line segment
  // set side to OUTSIDE or INSIDE
  // no ONSURF case b/c surface is curved
  //   starting on surf is handled above by selfflag
  // in axisymmetric plane, particle path is also curved
  // regardless of where particle starts, it can hit front or back of surf
  // use velocity vector at collision pt to determine side

  KK_POS_FLOAT dot = MathExtraKokkos::dot3(norm,vc);
  if (dot < static_cast<KK_POS_FLOAT>(0.0)) side = OUTSIDE;
  else side = INSIDE;

  param = static_cast<KK_POS_FLOAT>(t1/tdelta_a);
  return true;
};

/* ----------------------------------------------------------------------
   detect intersection between a directed line segment and a triangle
   intersection is defined as any line segment pt (including end pts)
     in common with any triangle pt (interior, edge, vertex)
   one exception is if both line end pts are in plane of triangle,
     then is NOT an intersection
   start,stop = end points of directed line segment, can have zero length
   v0,v1,v2 = 3 vertices of triangle
   norm = unit vector normal to triangle plane
     pointing OUTSIDE via right-hand rule
   return TRUE if there is an intersection, else FALSE
   if TRUE also return:
     point = pt of intersection
     param = intersection pt is this fraction along line (0-1 inclusive)
     side = side of B that was hit = OUTSIDE,INSIDE,ONSURF2OUT,ONSURF2IN
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
bool line_tri_intersect(KK_POS_FLOAT *start, KK_POS_FLOAT *stop,
                        KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *v2, KK_POS_FLOAT *norm,
                        KK_POS_FLOAT *point, KK_POS_FLOAT &param, int &side)
{
  KK_POS_FLOAT vec[3],start2stop[3],edge[3],pvec[3],xproduct[3];

  // if start,stop are on same side of triangle, no intersection
  // if start,stop are both in plane of triangle, no intersection

  MathExtraKokkos::sub3(start,v0,vec);
  KK_POS_FLOAT dotstart = MathExtraKokkos::dot3(norm,vec);
  MathExtraKokkos::sub3(stop,v0,vec);
  KK_POS_FLOAT dotstop = MathExtraKokkos::dot3(norm,vec);

  if (dotstart < static_cast<KK_POS_FLOAT>(0.0) && dotstop < static_cast<KK_POS_FLOAT>(0.0)) return false;
  if (dotstart > static_cast<KK_POS_FLOAT>(0.0) && dotstop > static_cast<KK_POS_FLOAT>(0.0)) return false;
  if (dotstart == static_cast<KK_POS_FLOAT>(0.0) && dotstop == static_cast<KK_POS_FLOAT>(0.0)) return false;

  // param = parametric distance from start to stop
  //   at which tri plane is intersected
  // force param to be 0.0 to 1.0 inclusive

  MathExtraKokkos::sub3(v0,start,vec);
  MathExtraKokkos::sub3(stop,start,start2stop);
  param = MathExtraKokkos::dot3(norm,vec) / MathExtraKokkos::dot3(norm,start2stop);
  param = MAX(param,static_cast<KK_POS_FLOAT>(0.0));
  param = MIN(param,static_cast<KK_POS_FLOAT>(1.0));

  // point = intersection pt with plane of triangle

  point[0] = start[0] + param * start2stop[0];
  point[1] = start[1] + param * start2stop[1];
  point[2] = start[2] + param * start2stop[2];

  // test if intersection pt is inside triangle
  // edge = edge vector of triangle
  // pvec = vector from triangle vertex to intersection point
  // xproduct = cross product of edge with pvec
  // if dot product of xproduct with norm < 0.0 for any of 3 edges,
  //   intersection point is outside tri
  // use EPSSQNEG instead of 0.0 for following case:
  //   intersection pt is on tri edge where 2 tris come together
  //   want it to detect collision with at least one of tris
  //   point can be epsilon away from edge
  //   this leads to xproduct being epsilon vec in opposite dirs for 2 tris
  //   this can lead to dot3() being negative espilon^2 for both tris,
  //     depending on direction of 2 tri norms
  //   thus this can lead to no collision with either tri
  //   typical observed dot values were -1.0e-18, so use EPSSQNEG = -1.0e-16

  MathExtraKokkos::sub3(v1,v0,edge);
  MathExtraKokkos::sub3(point,v0,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < -epssq(edge,v0)) return false;

  MathExtraKokkos::sub3(v2,v1,edge);
  MathExtraKokkos::sub3(point,v1,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < -epssq(edge,v1)) return false;

  MathExtraKokkos::sub3(v0,v2,edge);
  MathExtraKokkos::sub3(point,v2,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < -epssq(edge,v2)) return false;

  // there is a valid intersection with triangle
  // set side to ONSUFR, OUTSIDE, or INSIDE
  // if start point is inside or outside then side = same
  // if particle started on triangle, side = ONSURF OUT/IN based on dotstop

  if (dotstart < static_cast<KK_POS_FLOAT>(0.0)) side = INSIDE;
  else if (dotstart > static_cast<KK_POS_FLOAT>(0.0)) side = OUTSIDE;
  else if (dotstop > static_cast<KK_POS_FLOAT>(0.0)) side = ONSURF2OUT;
  else side = ONSURF2IN;

  return true;
};

/* ----------------------------------------------------------------------
   compute whether line intersects an orthogonal 2d quad cell
   intersection is defined as
     any line pt (interior, vertex) in common with
     any quad pt (interior, edge, vertex)
   v0,v1 and norm = 2 vertices of line and unit normal vec
   lo,hi = opposite corner pts of quad
   return 1 if intersection, else 0
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int line_quad_intersect(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *norm,
                        KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  int sum,side;
  KK_POS_FLOAT xlo,xhi,ylo,yhi,param;
  KK_POS_FLOAT b[3],e[3],point[3];

  xlo = lo[0];
  xhi = hi[0];
  ylo = lo[1];
  yhi = hi[1];

  // if either of line vertices are inside quad, intersection
  // use <= and >= so touching quad surface is same as inside it
  // important to do this test first, b/c whichside test can be epsilon off

  if (v0[0] >= xlo && v0[0] <= xhi && v0[1] >= ylo && v0[1] <= yhi) return 1;
  if (v1[0] >= xlo && v1[0] <= xhi && v1[1] >= ylo && v1[1] <= yhi) return 1;

  // if all 4 quad pts are on same side of line, no intersection

  sum = whichside(v0,norm,xlo,ylo,0.0);
  sum += whichside(v0,norm,xhi,ylo,0.0);
  sum += whichside(v0,norm,xlo,yhi,0.0);
  sum += whichside(v0,norm,xhi,yhi,0.0);

  if (sum == 4 || sum == -4) return 0;

  // test 4 quad edges for intersection with line
  // b,e = begin/end of quad edge line segment

  b[0] = xlo;   b[1] = ylo;   b[2] = 0.0;
  e[0] = xhi;   e[1] = ylo;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = 0.0;
  e[0] = xhi;   e[1] = yhi;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = yhi;   b[2] = 0.0;
  e[0] = xlo;   e[1] = yhi;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = 0.0;
  e[0] = xlo;   e[1] = ylo;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,point,param,side)) return 1;

  return 0;
};

/* ----------------------------------------------------------------------
   compute any intersection of edges of orthogonal 2d quad cell with a line
   line interior to quad cell has no intersection
   v0,v1 and norm = 2 vertices of line and unit normal vec
   lo,hi = opposite corner pts of quad
   return 1 if intersection, else 0
   return xc = intersection point if there is one
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int quad_line_intersect_point(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *norm,
                              KK_POS_FLOAT *lo, KK_POS_FLOAT *hi, KK_POS_FLOAT *xc)
{
  int side;
  KK_POS_FLOAT xlo,xhi,ylo,yhi,param;
  KK_POS_FLOAT b[3],e[3];

  xlo = lo[0];
  xhi = hi[0];
  ylo = lo[1];
  yhi = hi[1];

  // test 4 quad edges for intersection with line
  // b,e = begin/end of quad edge line segment

  b[0] = xlo;   b[1] = ylo;   b[2] = 0.0;
  e[0] = xhi;   e[1] = ylo;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = 0.0;
  e[0] = xhi;   e[1] = yhi;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = yhi;   b[2] = 0.0;
  e[0] = xlo;   e[1] = yhi;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = 0.0;
  e[0] = xlo;   e[1] = ylo;   e[2] = 0.0;
  if (line_line_intersect(b,e,v0,v1,norm,xc,param,side)) return 1;

  return 0;
};

/* ----------------------------------------------------------------------
   compute whether line touches iface of orthogonal 2d quad cell
   touch is defined as
     line end pt = any face pt (edge, vertex)
   v0,v1 = 2 vertices of line
   iface = 0 to 3 = XLO,XHI,YLO,YHI
   lo,hi = opposite corner pts of quad
   return 1 if touches, else 0
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int line_quad_face_touch(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, int iface,
                         KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  // value = position of face

  int dim = iface / 2;
  int other = dim ? 0 : 1;
  KK_POS_FLOAT value = iface % 2 ? hi[dim] : lo[dim];

  // check if either line vertex is within face

  if (v0[dim] == value) {
    if (v0[other] >= lo[other] && v0[other] <= hi[other]) return 1;
  }
  if (v1[dim] == value) {
    if (v1[other] >= lo[other] && v1[other] <= hi[other]) return 1;
  }

  return 0;
};

/* ----------------------------------------------------------------------
   compute whether triangle intersects an orthogonal 3d hex cell
   intersection is defined as
     any triangle pt (interior, edge, vertex) in common with
     any hex pt (interior, face, edge, vertex)
   v0,v1,v2 and norm = 3 vertices of triangle and unit normal vec
   lo,hi = opposite corner pts of hex
   return 1 if intersection, else 0
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int tri_hex_intersect(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *v2, KK_POS_FLOAT *norm,
                      KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  int sum,side;
  KK_POS_FLOAT xlo,xhi,ylo,yhi,zlo,zhi,param;
  KK_POS_FLOAT b[3],e[3],h0[3],h1[3],h2[3],h3[3],n[3],point[3];

  xlo = lo[0];
  xhi = hi[0];
  ylo = lo[1];
  yhi = hi[1];
  zlo = lo[2];
  zhi = hi[2];

  // if any of 3 tri vertices are inside hex, intersection
  // use <= and >= so touching hex surface is same as inside it
  // important to do this test first, b/c whichside test can be epsilon off

  if (v0[0] >= xlo && v0[0] <= xhi && v0[1] >= ylo && v0[1] <= yhi &&
      v0[2] >= zlo && v0[2] <= zhi) return 1;

  if (v1[0] >= xlo && v1[0] <= xhi && v1[1] >= ylo && v1[1] <= yhi &&
      v1[2] >= zlo && v1[2] <= zhi) return 1;

  if (v2[0] >= xlo && v2[0] <= xhi && v2[1] >= ylo && v2[1] <= yhi &&
      v2[2] >= zlo && v2[2] <= zhi) return 1;

  // if all 8 hex pts are on same side of tri plane, no intersection

  sum = whichside(v0,norm,xlo,ylo,zlo);
  sum += whichside(v0,norm,xhi,ylo,zlo);
  sum += whichside(v0,norm,xlo,yhi,zlo);
  sum += whichside(v0,norm,xhi,yhi,zlo);
  sum += whichside(v0,norm,xlo,ylo,zhi);
  sum += whichside(v0,norm,xhi,ylo,zhi);
  sum += whichside(v0,norm,xlo,yhi,zhi);
  sum += whichside(v0,norm,xhi,yhi,zhi);
  if (sum == 8 || sum == -8) return 0;

  // test 12 hex edges for intersection with tri
  // b,e = begin/end of hex edge line segment

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = ylo;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zhi;
  e[0] = xhi;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zhi;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xlo;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zhi;
  e[0] = xlo;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zhi;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xlo;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zlo;
  e[0] = xlo;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  b[0] = xhi;   b[1] = yhi;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,point,param,side)) return 1;

  // test 3 tri edges for intersection with 6 faces of hex
  // h0,h1,h2,h3 = 4 corner pts of hex face
  // n = normal to xyz faces, depends on vertex ordering
  // each face is treated as 2 triangles -> 6 tests per face

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xlo;  h1[1] = yhi;  h1[2] = zlo;
  h2[0] = xlo;  h2[1] = yhi;  h2[2] = zhi;
  h3[0] = xlo;  h3[1] = ylo;  h3[2] = zhi;
  n[0]  = 1.0;  n[1]  = 0.0;  n[2]  = 0.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  h0[0] = h1[0] = h2[0] = h3[0] = xhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xhi;  h1[1] = ylo;  h1[2] = zlo;
  h2[0] = xhi;  h2[1] = ylo;  h2[2] = zhi;
  h3[0] = xlo;  h3[1] = ylo;  h3[2] = zhi;
  n[0]  = 0.0;  n[1]  = -1.0;  n[2]  = 0.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  h0[1] = h1[1] = h2[1] = h3[1] = yhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xhi;  h1[1] = ylo;  h1[2] = zlo;
  h2[0] = xhi;  h2[1] = yhi;  h2[2] = zlo;
  h3[0] = xlo;  h3[1] = yhi;  h3[2] = zlo;
  n[0]  = 0.0;  n[1]  = 0.0;  n[2]  = 1.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  h0[2] = h1[2] = h2[2] = h3[2] = zhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,point,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,point,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,point,param,side)) return 1;

  return 0;
};

/* ----------------------------------------------------------------------
   compute any intersection of edges/faces of orthogonal 3d hex cell with a tri
   tri interior to quad cell has no intersection
   v0,v1,v2 and norm = 3 vertices of triangle and unit normal vec
   lo,hi = opposite corner pts of hex
   return 1 if intersection, else 0
   return xc = intersection point if there is one
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int hex_tri_intersect_point(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *v2, KK_POS_FLOAT *norm,
                            KK_POS_FLOAT *lo, KK_POS_FLOAT *hi, KK_POS_FLOAT *xc)
{
  int side;
  KK_POS_FLOAT xlo,xhi,ylo,yhi,zlo,zhi,param;
  KK_POS_FLOAT b[3],e[3],h0[3],h1[3],h2[3],h3[3],n[3];

  xlo = lo[0];
  xhi = hi[0];
  ylo = lo[1];
  yhi = hi[1];
  zlo = lo[2];
  zhi = hi[2];

  // test 12 hex edges for intersection with tri
  // b,e = begin/end of hex edge line segment

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = ylo;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zhi;
  e[0] = xhi;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zhi;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xlo;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zlo;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zhi;
  e[0] = xlo;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zhi;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = ylo;   b[2] = zlo;
  e[0] = xlo;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = ylo;   b[2] = zlo;
  e[0] = xhi;   e[1] = ylo;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xlo;   b[1] = yhi;   b[2] = zlo;
  e[0] = xlo;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  b[0] = xhi;   b[1] = yhi;   b[2] = zlo;
  e[0] = xhi;   e[1] = yhi;   e[2] = zhi;
  if (line_tri_intersect(b,e,v0,v1,v2,norm,xc,param,side)) return 1;

  // test 3 tri edges for intersection with 6 faces of hex
  // h0,h1,h2,h3 = 4 corner pts of hex face
  // n = normal to xyz faces, depends on vertex ordering
  // each face is treated as 2 triangles -> 6 tests per face

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xlo;  h1[1] = yhi;  h1[2] = zlo;
  h2[0] = xlo;  h2[1] = yhi;  h2[2] = zhi;
  h3[0] = xlo;  h3[1] = ylo;  h3[2] = zhi;
  n[0]  = 1.0;  n[1]  = 0.0;  n[2]  = 0.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  h0[0] = h1[0] = h2[0] = h3[0] = xhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xhi;  h1[1] = ylo;  h1[2] = zlo;
  h2[0] = xhi;  h2[1] = ylo;  h2[2] = zhi;
  h3[0] = xlo;  h3[1] = ylo;  h3[2] = zhi;
  n[0]  = 0.0;  n[1]  = -1.0;  n[2]  = 0.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  h0[1] = h1[1] = h2[1] = h3[1] = yhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  h0[0] = xlo;  h0[1] = ylo;  h0[2] = zlo;
  h1[0] = xhi;  h1[1] = ylo;  h1[2] = zlo;
  h2[0] = xhi;  h2[1] = yhi;  h2[2] = zlo;
  h3[0] = xlo;  h3[1] = yhi;  h3[2] = zlo;
  n[0]  = 0.0;  n[1]  = 0.0;  n[2]  = 1.0;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  h0[2] = h1[2] = h2[2] = h3[2] = zhi;

  if (line_tri_intersect(v0,v1,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h1,h2,n,xc,param,side) ||
      line_tri_intersect(v0,v1,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v1,v2,h0,h2,h3,n,xc,param,side) ||
      line_tri_intersect(v2,v0,h0,h2,h3,n,xc,param,side)) return 1;

  return 0;
};

/* ----------------------------------------------------------------------
   compute whether triangle touches iface of orthogonal 3d hex cell
   touch is defined as
     triangle corner pt = any face pt (interior, edge, vertex)
   v0,v1,v2 = 3 vertices of triangle
   iface = 0 to 5 = XLO,XHI,YLO,YHI,ZLO,ZHI
   lo,hi = opposite corner pts of quad
   return 1 if touches, else 0
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int tri_hex_face_touch(KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *v2, int iface,
                       KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  // value = position of face

  int dim = iface / 2;
  int other1,other2;
  if (dim == 0) {
    other1 = 1; other2 = 2;
  } else if (dim == 1) {
    other1 = 0; other2 = 2;
  } else if (dim == 2) {
    other1 = 0; other2 = 1;
  }
  KK_POS_FLOAT value = iface % 2 ? hi[dim] : lo[dim];

  // check if any triangle vertex is within face

  if (v0[dim] == value) {
    if (v0[other1] >= lo[other1] && v0[other1] <= hi[other1] &&
        v0[other2] >= lo[other2] && v0[other2] <= hi[other2]) return 1;
  }
  if (v1[dim] == value) {
    if (v1[other1] >= lo[other1] && v1[other1] <= hi[other1] &&
        v1[other2] >= lo[other2] && v1[other2] <= hi[other2]) return 1;
  }
  if (v2[dim] == value) {
    if (v2[other1] >= lo[other1] && v2[other1] <= hi[other1] &&
        v2[other2] >= lo[other2] && v2[other2] <= hi[other2]) return 1;
  }

  return 0;
};

/* ----------------------------------------------------------------------
   determine if point x lies on surface of hex defined by lo and hi
   return 1 if it does, 0 if not
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int point_on_hex(KK_POS_FLOAT *x, KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  if ((x[0] == lo[0] || x[0] == hi[0]) &&
      x[1] >= lo[1] && x[1] <= hi[1] && x[2] >= lo[2] && x[2] <= hi[2])
    return 1;
  if ((x[1] == lo[1] || x[1] == hi[1]) &&
      x[0] >= lo[0] && x[0] <= hi[0] && x[2] >= lo[2] && x[2] <= hi[2])
    return 1;
  if ((x[2] == lo[2] || x[2] == hi[2]) &&
      x[0] >= lo[0] && x[0] <= hi[0] && x[1] >= lo[1] && x[1] <= hi[1])
    return 1;
  return 0;
};

/* ----------------------------------------------------------------------
   determine if point x lies inside or on surface of hex defined by lo and hi
   return 1 if it does, 0 if not
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int point_in_hex(KK_POS_FLOAT *x, KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  if (x[0] >= lo[0] && x[0] <= hi[0] &&
      x[1] >= lo[1] && x[1] <= hi[1] &&
      x[2] >= lo[2] && x[2] <= hi[2]) return 1;
  return 0;
};

/* ----------------------------------------------------------------------
   determine if point x lies on edge or inside of tri defined by p1,p2,p3
   return 1 if it does, 0 if not
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int point_in_tri(KK_POS_FLOAT *x, KK_POS_FLOAT *p1, KK_POS_FLOAT *p2, KK_POS_FLOAT *p3, KK_POS_FLOAT *norm)
{
  // if not in plane of tri, then not inside tri

  if (whichside(p1,norm,x[0],x[1],x[2])) return 0;

  // enorm123 = 3 vecs normal to each edge of tri
  // are in plane of tri, pointing towards center of tri
  // enorms are NOT unit vectors

  KK_POS_FLOAT enorm1[3],enorm2[3],enorm3[3];

  KK_POS_FLOAT diff[3];
  MathExtraKokkos::sub3(p2,p1,diff);
  MathExtraKokkos::cross3(norm,diff,enorm1);
  MathExtraKokkos::sub3(p3,p2,diff);
  MathExtraKokkos::cross3(norm,diff,enorm2);
  MathExtraKokkos::sub3(p1,p3,diff);
  MathExtraKokkos::cross3(norm,diff,enorm3);

  // if (pt - vertex) dotted into tri edge normal < 0, then outside tri

  MathExtraKokkos::sub3(x,p1,diff);
  if (MathExtraKokkos::dot3(diff,enorm1) < static_cast<KK_POS_FLOAT>(0.0)) return 0;
  MathExtraKokkos::sub3(x,p2,diff);
  if (MathExtraKokkos::dot3(diff,enorm2) < static_cast<KK_POS_FLOAT>(0.0)) return 0;
  MathExtraKokkos::sub3(x,p3,diff);
  if (MathExtraKokkos::dot3(diff,enorm3) < static_cast<KK_POS_FLOAT>(0.0)) return 0;
  return 1;
};

/* ----------------------------------------------------------------------
   compute distance bewteen a point X and line segment (P1,P2)
   distance = nearest distance to any point on line segment
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT distsq_point_line(KK_POS_FLOAT *x, KK_POS_FLOAT *p1, KK_POS_FLOAT *p2)
{
  // A = vector from P1 to X
  // B = vector from P1 to P2

  KK_POS_FLOAT a[3],b[3],c[3];
  MathExtraKokkos::sub3(x,p1,a);
  MathExtraKokkos::sub3(p2,p1,b);

  // let P = projected point on infinite P1 to P2 line that is closest to X
  // alpha = fraction of distance from P1 to P2 that P is at
  // alpha can be < 0, or between 0 to 1, or > 1

  KK_POS_FLOAT alpha = MathExtraKokkos::dot3(a,b)/MathExtraKokkos::lensq3(b);

  // C = vector from point on P1P2 line to X
  // if alpha < 0.0, point on line is P1
  // if alpha > 1.0, point on line is P2
  // else point on line is P1 + alpha*(P2-P1)

  if (alpha >= static_cast<KK_POS_FLOAT>(1.0)) MathExtraKokkos::sub3(x,p2,c);
  else if (alpha > static_cast<KK_POS_FLOAT>(0.0)) {
    a[0] = p1[0] + alpha*b[0];
    a[1] = p1[1] + alpha*b[1];
    a[2] = p1[2] + alpha*b[2];
    MathExtraKokkos::sub3(x,a,c);
  } else MathExtraKokkos::sub3(x,p1,c);

  // return length of C

  return MathExtraKokkos::lensq3(c);
};

/* ----------------------------------------------------------------------
   compute distance bewteen a point X and triangle (P1,P2,P3) with NORM
   distance = nearest distance to any point within 2d triangle surface
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT distsq_point_tri(KK_POS_FLOAT *x, KK_POS_FLOAT *p1, KK_POS_FLOAT *p2, KK_POS_FLOAT *p3,
                        KK_POS_FLOAT *norm)
{
  KK_POS_FLOAT a[3],point[3],edge[3],pvec[3],xproduct[3];

  // A = vector from P1 to X

  MathExtraKokkos::sub3(x,p1,a);

  // point = projected point on infinite triangle plane
  // pdistsq = projected distance to plane

  KK_POS_FLOAT alpha = MathExtraKokkos::dot3(a,norm);
  point[0] = x[0] - alpha*norm[0];
  point[1] = x[1] - alpha*norm[1];
  point[2] = x[2] - alpha*norm[2];

  MathExtraKokkos::sub3(x,point,a);
  KK_POS_FLOAT pdistsq = MathExtraKokkos::lensq3(a);

  // test if projected point is inside triangle
  // edge = edge vector of triangle
  // pvec = vector from triangle vertex to projected point
  // xproduct = cross product of edge with pvec
  // if dot product of xproduct with norm < 0.0 for any of 3 edges,
  //   projected point is outside tri
  // if inside, return projected distance to plane

  int inside = 1;

  MathExtraKokkos::sub3(p2,p1,edge);
  MathExtraKokkos::sub3(point,p1,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < static_cast<KK_POS_FLOAT>(0.0)) inside = 0;

  MathExtraKokkos::sub3(p3,p2,edge);
  MathExtraKokkos::sub3(point,p2,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < static_cast<KK_POS_FLOAT>(0.0)) inside = 0;

  MathExtraKokkos::sub3(p1,p3,edge);
  MathExtraKokkos::sub3(point,p3,pvec);
  MathExtraKokkos::cross3(edge,pvec,xproduct);
  if (MathExtraKokkos::dot3(xproduct,norm) < static_cast<KK_POS_FLOAT>(0.0)) inside = 0;

  if (inside) return pdistsq;

  // projected point is outside triangle
  // compute minimum distance to any of 3 triangle edges
  // return sum of min distance and projected distance

  KK_POS_FLOAT rsq = distsq_point_line(point,p1,p2);
  rsq = MIN(rsq,distsq_point_line(point,p2,p3));
  rsq = MIN(rsq,distsq_point_line(point,p3,p1));
  return rsq + pdistsq;
};

/* ----------------------------------------------------------------------
   compute distance bewteen a line segmeht XY and 2d quad lo/hi
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT dist_line_quad(KK_POS_FLOAT *x, KK_POS_FLOAT *y, KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  KK_POS_FLOAT distsq;
  KK_POS_FLOAT pt[3],e1[3],e2[3];

  pt[2] = e1[2] = e2[2] = 0.0;

  // distance between 4 corner pts of quad and line segment

  pt[0] = lo[0]; pt[1] = lo[1];
  distsq = distsq_point_line(pt,x,y);
  pt[0] = hi[0]; pt[1] = lo[1];
  distsq = MIN(distsq,distsq_point_line(pt,x,y));
  pt[0] = lo[0]; pt[1] = hi[1];
  distsq = MIN(distsq,distsq_point_line(pt,x,y));
  pt[0] = hi[0]; pt[1] = hi[1];
  distsq = MIN(distsq,distsq_point_line(pt,x,y));

  // distance between line segment end pts and 4 quad edges

  e1[0] = lo[0]; e1[1] = lo[1]; e2[0] = lo[0]; e2[1] = hi[1];
  distsq = MIN(distsq,distsq_point_line(x,e1,e2));
  distsq = MIN(distsq,distsq_point_line(y,e1,e2));

  e1[0] = lo[0]; e1[1] = hi[1]; e2[0] = hi[0]; e2[1] = hi[1];
  distsq = MIN(distsq,distsq_point_line(x,e1,e2));
  distsq = MIN(distsq,distsq_point_line(y,e1,e2));

  e1[0] = hi[0]; e1[1] = hi[1]; e2[0] = hi[0]; e2[1] = lo[1];
  distsq = MIN(distsq,distsq_point_line(x,e1,e2));
  distsq = MIN(distsq,distsq_point_line(y,e1,e2));

  e1[0] = hi[0]; e1[1] = lo[1]; e2[0] = lo[0]; e2[1] = lo[1];
  distsq = MIN(distsq,distsq_point_line(x,e1,e2));
  distsq = MIN(distsq,distsq_point_line(y,e1,e2));

  return Kokkos::sqrt(distsq);
};

/* ----------------------------------------------------------------------
   compute distance bewteen a triangle XYZ with norm and 3d hex lo/hi
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT dist_tri_hex(KK_POS_FLOAT *x, KK_POS_FLOAT *y, KK_POS_FLOAT *z, KK_POS_FLOAT *norm,
                    KK_POS_FLOAT *lo, KK_POS_FLOAT *hi)
{
  KK_POS_FLOAT distsq;
  KK_POS_FLOAT pt[8][3],face[3];

  // convert lo/hi to 8 corner pts

  pt[0][0] = lo[0]; pt[0][1] = lo[1]; pt[0][2] = lo[2];
  pt[1][0] = hi[0]; pt[1][1] = lo[1]; pt[1][2] = lo[2];
  pt[2][0] = lo[0]; pt[2][1] = hi[1]; pt[2][2] = lo[2];
  pt[3][0] = hi[0]; pt[3][1] = hi[1]; pt[3][2] = lo[2];
  pt[4][0] = lo[0]; pt[4][1] = lo[1]; pt[4][2] = hi[2];
  pt[5][0] = hi[0]; pt[5][1] = lo[1]; pt[5][2] = hi[2];
  pt[6][0] = lo[0]; pt[6][1] = hi[1]; pt[6][2] = hi[2];
  pt[7][0] = hi[0]; pt[7][1] = hi[1]; pt[7][2] = hi[2];

  // distance between 8 corner pts of hex and tri

  distsq = distsq_point_tri(pt[0],x,y,z,norm);
  distsq = MIN(distsq,distsq_point_tri(pt[1],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[2],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[3],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[4],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[5],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[6],x,y,z,norm));
  distsq = MIN(distsq,distsq_point_tri(pt[7],x,y,z,norm));

  // distance between tri corner pts and 6 hex faces (2 tris per face)

  face[0] = -1.0; face[1] = 0.0; face[2] = 0.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[4],pt[6],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[4],pt[6],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[4],pt[6],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[6],pt[2],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[6],pt[2],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[6],pt[2],face));

  face[0] = 1.0; face[1] = 0.0; face[2] = 0.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[1],pt[3],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[1],pt[3],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[1],pt[3],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[1],pt[7],pt[5],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[1],pt[7],pt[5],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[1],pt[7],pt[5],face));

  face[0] = 0.0; face[1] = -1.0; face[2] = 0.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[1],pt[5],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[1],pt[5],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[1],pt[5],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[5],pt[4],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[5],pt[4],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[5],pt[4],face));

  face[0] = 0.0; face[1] = 1.0; face[2] = 0.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[2],pt[6],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[2],pt[6],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[2],pt[6],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[2],pt[7],pt[3],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[2],pt[7],pt[3],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[2],pt[7],pt[3],face));

  face[0] = 0.0; face[1] = 0.0; face[2] = -1.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[2],pt[3],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[2],pt[3],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[2],pt[3],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[0],pt[3],pt[1],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[0],pt[3],pt[1],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[0],pt[3],pt[1],face));

  face[0] = 0.0; face[1] = 0.0; face[2] = 1.0;
  distsq = MIN(distsq,distsq_point_tri(x,pt[4],pt[5],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[4],pt[5],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[4],pt[5],pt[7],face));
  distsq = MIN(distsq,distsq_point_tri(x,pt[4],pt[7],pt[6],face));
  distsq = MIN(distsq,distsq_point_tri(y,pt[4],pt[7],pt[6],face));
  distsq = MIN(distsq,distsq_point_tri(z,pt[4],pt[7],pt[6],face));

  return Kokkos::sqrt(distsq);
};

/* ----------------------------------------------------------------------
   return minimum fractional distance that X is from line pts V0 or V1
   lensq = length of line
   frac = (length of X-V0 or X-V1) / lensq
   return fracsq = square of frac
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT line_fraction(KK_POS_FLOAT *x, KK_POS_FLOAT *v0, KK_POS_FLOAT *v1)
{
  KK_POS_FLOAT segment[3];

  MathExtraKokkos::sub3(v0,v1,segment);
  KK_POS_FLOAT lensq = MathExtraKokkos::lensq3(segment);

  MathExtraKokkos::sub3(x,v0,segment);
  KK_POS_FLOAT fracsq = MathExtraKokkos::lensq3(segment)/lensq;
  MathExtraKokkos::sub3(x,v1,segment);
  fracsq = MIN(fracsq,MathExtraKokkos::lensq3(segment)/lensq);

  return fracsq;
};

/* ----------------------------------------------------------------------
   return minimum fractional distance that X is from triangle pts V0, V1, V2
   lensq = min length of any of 3 triangle edges
   frac = (length of X-V0 or X-V1 or X-V2) / lensq
   return fracsq = square of frac
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
KK_POS_FLOAT tri_fraction(KK_POS_FLOAT *x, KK_POS_FLOAT *v0, KK_POS_FLOAT *v1, KK_POS_FLOAT *v2)
{
  KK_POS_FLOAT segment[3];

  MathExtraKokkos::sub3(v0,v1,segment);
  KK_POS_FLOAT lensq = MathExtraKokkos::lensq3(segment);
  MathExtraKokkos::sub3(v1,v2,segment);
  lensq = MIN(lensq,MathExtraKokkos::lensq3(segment));
  MathExtraKokkos::sub3(v0,v2,segment);
  lensq = MIN(lensq,MathExtraKokkos::lensq3(segment));

  MathExtraKokkos::sub3(x,v0,segment);
  KK_POS_FLOAT fracsq = MathExtraKokkos::lensq3(segment)/lensq;
  MathExtraKokkos::sub3(x,v1,segment);
  fracsq = MIN(fracsq,MathExtraKokkos::lensq3(segment)/lensq);
  MathExtraKokkos::sub3(x,v2,segment);
  fracsq = MIN(fracsq,MathExtraKokkos::lensq3(segment)/lensq);

  return fracsq;
};

/* ---------------------------------------------------------------------- */

}
