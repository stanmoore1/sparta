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

RegionStyle(plane/kk,RegPlaneKokkos)

#else

#ifndef SPARTA_REGION_PLANE_KOKKOS_H
#define SPARTA_REGION_PLANE_KOKKOS_H

#include "region_plane.h"

#include "kokkos_base.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

struct TagRegPlaneMatchAll{};

class RegPlaneKokkos : public RegPlane, public KokkosBase {

 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  RegPlaneKokkos(class SPARTA *, int, char **);
  RegPlaneKokkos(class SPARTA *sparta);
  ~RegPlaneKokkos() override;

  void match_all_kokkos(DAT::tdual_int_1d) override;

  // flatten to a single-token postfix stream; see region_prim_kokkos.h

  int flatten_region_kokkos(tdual_region_token_1d &k_tokens) override
  {
    region_token_grow(k_tokens,1);
    RegionTokenKK &t = k_tokens.view_host()[0];
    t.type = RKK_TOK_PRIM;
    RegionPrimKK &p = t.prim;
    p.style = RKK_PLANE;
    p.interior = interior;
    p.axis = 0;
    p.a = p.b = p.c = p.d = p.e = p.f = 0.0;
    p.n0 = p.n1 = p.n2 = 0.0;
    p.a = xp; p.b = yp; p.c = zp;
    p.n0 = normal[0]; p.n1 = normal[1]; p.n2 = normal[2];
    k_tokens.modify_host();
    k_tokens.sync_device();
    return 1;
  }


  KOKKOS_INLINE_FUNCTION
  void operator()(TagRegPlaneMatchAll, const int&) const;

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
    // the point and normal are double, as in the host Region
    const double xd = static_cast<double>(x), yd = static_cast<double>(y);  // KK_DOUBLE: region parameters
    const double zd = static_cast<double>(z);  // KK_DOUBLE: region parameters
    const KK_POS_FLOAT dot =
      static_cast<KK_POS_FLOAT>((xd-xp)*normal[0] + (yd-yp)*normal[1] + (zd-zp)*normal[2]);

    if (dot >= static_cast<KK_POS_FLOAT>(0.0)) return 1;
    return 0;
  }
};

}

#endif
#endif

