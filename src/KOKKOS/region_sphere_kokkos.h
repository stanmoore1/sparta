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

RegionStyle(sphere/kk,RegSphereKokkos)

#else

#ifndef SPARTA_REGION_SPHERE_KOKKOS_H
#define SPARTA_REGION_SPHERE_KOKKOS_H

#include "region_sphere.h"

#include "kokkos_base.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

struct TagRegSphereMatchAll{};

class RegSphereKokkos : public RegSphere, public KokkosBase {

 public:
  typedef DeviceType device_type;
  typedef ArrayTypes<DeviceType> AT;

  RegSphereKokkos(class SPARTA *, int, char **);
  RegSphereKokkos(class SPARTA *sparta);
  ~RegSphereKokkos() override;

  void match_all_kokkos(DAT::tdual_int_1d) override;

  // flatten to a single-token postfix stream; see region_prim_kokkos.h

  int flatten_region_kokkos(tdual_region_token_1d &k_tokens) override
  {
    region_token_grow(k_tokens,1);
    RegionTokenKK &t = k_tokens.view_host()[0];
    t.type = RKK_TOK_PRIM;
    RegionPrimKK &p = t.prim;
    p.style = RKK_SPHERE;
    p.interior = interior;
    p.axis = 0;
    p.a = p.b = p.c = p.d = p.e = p.f = 0.0;
    p.n0 = p.n1 = p.n2 = 0.0;
    p.a = xc; p.b = yc; p.c = zc; p.d = radius;
    k_tokens.modify_host();
    k_tokens.sync_device();
    return 1;
  }


  KOKKOS_INLINE_FUNCTION
  void operator()(TagRegSphereMatchAll, const int&) const;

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
    // the center and radius are double, as in the host Region
    const double xd = static_cast<double>(x), yd = static_cast<double>(y);  // KK_DOUBLE: region parameters
    const double zd = static_cast<double>(z);  // KK_DOUBLE: region parameters
    KK_POS_FLOAT delx = static_cast<KK_POS_FLOAT>(xd - xc);
    KK_POS_FLOAT dely = static_cast<KK_POS_FLOAT>(yd - yc);
    KK_POS_FLOAT delz = static_cast<KK_POS_FLOAT>(zd - zc);
    KK_POS_FLOAT r = Kokkos::sqrt(delx*delx + dely*dely + delz*delz);

    if (static_cast<double>(r) <= radius) return 1;  // KK_DOUBLE: radius is double
    return 0;
  }
};

}

#endif
#endif

