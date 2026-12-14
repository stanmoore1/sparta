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

#ifdef REGION_CLASS

RegionStyle(cylinder/kk,RegCylinderKokkos)

#else

#ifndef SPARTA_REGION_CYLINDER_KOKKOS_H
#define SPARTA_REGION_CYLINDER_KOKKOS_H

#include "region_cylinder.h"

#include "kokkos_base.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

struct TagRegCylinderMatchAll{};

class RegCylinderKokkos : public RegCylinder, public KokkosBase {

 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  RegCylinderKokkos(class SPARTA *, int, char **);
  RegCylinderKokkos(class SPARTA *sparta);
  ~RegCylinderKokkos() override;

  void match_all_kokkos(DAT::tdual_int_1d) override;

  // flatten to a single-token postfix stream; see region_prim_kokkos.h

  int flatten_region_kokkos(tdual_region_token_1d &k_tokens) override
  {
    region_token_grow(k_tokens,1);
    RegionTokenKK &t = k_tokens.view_host()[0];
    t.type = RKK_TOK_PRIM;
    RegionPrimKK &p = t.prim;
    p.style = RKK_CYLINDER;
    p.interior = interior;
    p.axis = 0;
    p.a = p.b = p.c = p.d = p.e = p.f = 0.0;
    p.n0 = p.n1 = p.n2 = 0.0;
    p.axis = (axis == 'x') ? 0 : ((axis == 'y') ? 1 : 2);
    p.a = c1; p.b = c2; p.c = radius; p.d = lo; p.e = hi;
    k_tokens.modify_host();
    k_tokens.sync_device();
    return 1;
  }


  KOKKOS_INLINE_FUNCTION
  void operator()(TagRegCylinderMatchAll, const int&) const;

  KOKKOS_INLINE_FUNCTION
  int match_kokkos(KK_POS_FLOAT x, KK_POS_FLOAT y, KK_POS_FLOAT z) const
  {
    return !(k_inside(x,y,z) ^ interior);
  }

 private:
  int groupbit;
  typename AT::t_int_1d d_match;
  t_particle_1d d_particles;

  KOKKOS_INLINE_FUNCTION
  int k_inside(KK_POS_FLOAT x, KK_POS_FLOAT y, KK_POS_FLOAT z) const
  {
    KK_POS_FLOAT del1,del2,dist;
    int inside;
    // the parameters are double, as in the host Region: compare in double
    const double xd = static_cast<double>(x), yd = static_cast<double>(y);  // KK_DOUBLE: region parameters
    const double zd = static_cast<double>(z);  // KK_DOUBLE: region parameters

    if (axis == 'x') {
      del1 = static_cast<KK_POS_FLOAT>(yd - c1);
      del2 = static_cast<KK_POS_FLOAT>(zd - c2);
      dist = Kokkos::sqrt(del1*del1 + del2*del2);
      if (static_cast<double>(dist) <= radius && xd >= lo && xd <= hi)  // KK_DOUBLE: radius
        inside = 1;
      else inside = 0;
    } else if (axis == 'y') {
      del1 = static_cast<KK_POS_FLOAT>(xd - c1);
      del2 = static_cast<KK_POS_FLOAT>(zd - c2);
      dist = Kokkos::sqrt(del1*del1 + del2*del2);
      if (static_cast<double>(dist) <= radius && yd >= lo && yd <= hi)  // KK_DOUBLE: radius
        inside = 1;
      else inside = 0;
    } else {
      del1 = static_cast<KK_POS_FLOAT>(xd - c1);
      del2 = static_cast<KK_POS_FLOAT>(yd - c2);
      dist = Kokkos::sqrt(del1*del1 + del2*del2);
      if (static_cast<double>(dist) <= radius && zd >= lo && zd <= hi)  // KK_DOUBLE: radius
        inside = 1;
      else inside = 0;
    }

    return inside;
  }
};

}

#endif
#endif

