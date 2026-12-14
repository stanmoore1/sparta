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

#ifdef SURF_COLLIDE_CLASS

SurfCollideStyle(td/kk,SurfCollideTDKokkos)

#else

#ifndef SPARTA_SURF_COLLIDE_TD_KOKKOS_H
#define SPARTA_SURF_COLLIDE_TD_KOKKOS_H

#include "surf_collide_td.h"
#include "kokkos_type.h"
#include "math_extra_kokkos.h"
#include "Kokkos_Random.hpp"
#include "rand_pool_wrap.h"
#include "kokkos_copy.h"
#include "fix_ambipolar_kokkos.h"
#include "fix_vibmode_kokkos.h"
#include "surf_react_global_kokkos.h"
#include "surf_react_prob_kokkos.h"
#include "surf_react_adsorb_kokkos.h"

namespace SPARTA_NS {

class SurfCollideTDKokkos : public SurfCollideTD {
 public:

  enum{NONE,DISCRETE,SMOOTH};                              // several files
  enum{PKEEP,PINSERT,PDONE,PDISCARD,PENTRY,PEXIT,PSURF};   // several files

  SurfCollideTDKokkos(class SPARTA *, int, char **);
  SurfCollideTDKokkos(class SPARTA *);
  ~SurfCollideTDKokkos();
  void init();
  void dynamic();
  void pre_collide();
  void post_collide();
  void backup();
  void restore();

 private:
  double boltz;
  int rotstyle, vibstyle;

#ifndef SPARTA_KOKKOS_EXACT
  Kokkos::Random_XorShift64_Pool<DeviceType> rand_pool;
  typedef typename Kokkos::Random_XorShift64_Pool<DeviceType>::generator_type rand_type;
#else
  RandPoolWrap rand_pool;
  typedef RandWrap rand_type;
#endif

  RanKnuth* random_backup;

  DAT::t_kkfloat_1d d_t_persurf;

  // bigint scalars: mirror SurfCollide::nsingle and Surf::nreact_one,
  //   which can exceed 2^31 in one step at large per-proc particle counts

  typedef Kokkos::DualView<bigint[2], DeviceType::array_layout, DeviceType> tdual_bigint_2;
  typedef tdual_bigint_2::t_dev t_bigint_2;
  typedef tdual_bigint_2::t_host t_host_bigint_2;
  t_bigint_2 d_scalars;
  t_host_bigint_2 h_scalars;

  DAT::t_bigint_scalar d_nsingle;
  DAT::t_bigint_scalar d_nreact_one;

  HAT::t_bigint_scalar h_nsingle;
  HAT::t_bigint_scalar h_nreact_one;

  t_particle_1d d_particles;
  t_species_1d d_species;

  int ambi_flag,vibmode_flag;
  FixAmbipolarKokkos* afix_kk;
  FixVibmodeKokkos* vfix_kk;
  KKCopy<FixAmbipolarKokkos> fix_ambi_kk_copy;
  KKCopy<FixVibmodeKokkos> fix_vibmode_kk_copy;

  // the active surf react models this model may dispatch to, partitioned by
  //   style.  Two representations, selected by SPARTA_KOKKOS_FIXED_LISTS (see
  //   kokkos_type.h); the device dispatch site in collide_kokkos() below is
  //   written once, against the KK_SR_* accessors defined there.

#ifdef SPARTA_KOKKOS_FIXED_LISTS
  int sr_type_list[KOKKOS_MAX_TOT_SURF_REACT];
  int sr_map[KOKKOS_MAX_TOT_SURF_REACT];
  KKCopy<SurfReactGlobalKokkos> sr_kk_global_copy[KOKKOS_MAX_SURF_REACT_PER_TYPE];
  KKCopy<SurfReactProbKokkos> sr_kk_prob_copy[KOKKOS_MAX_SURF_REACT_PER_TYPE];
  KKCopy<SurfReactAdsorbKokkos> sr_kk_adsorb_copy[KOKKOS_MAX_SURF_REACT_PER_TYPE];
#else
  DAT::tdual_int_1d k_sr_type_list,k_sr_map;
  DAT::t_int_1d d_sr_type_list,d_sr_map;
  DAT::tdual_char_1d k_sr_global,k_sr_prob,k_sr_adsorb;
  DAT::t_char_1d d_sr_global,d_sr_prob,d_sr_adsorb;
#endif

 public:

  /* ----------------------------------------------------------------------
     particle collision with surface with optional chemistry
     ip = particle with current x = collision pt, current v = incident v
     isurf = index of surface element
     norm = surface normal unit vector
     isr = index of reaction model if >= 0, -1 for no chemistry
     ip = set to NULL if destroyed by chemistry
     return jp = new particle if created by chemistry
     return reaction = index of reaction (1 to N) that took place, 0 = no reaction
     resets particle(s) to post-collision outward velocity
  ------------------------------------------------------------------------- */

  template<int REACT, int ATOMIC_REDUCTION>
  KOKKOS_INLINE_FUNCTION
  OnePartKK* collide_kokkos(OnePartKK *&ip, KK_POS_FLOAT &,
                                    int isurf, const KK_POS_FLOAT *norm, int isr, int &reaction,
                                    const DAT::t_int_scalar &d_retry, const DAT::t_int_scalar &d_nlocal) const
  {
    if (ATOMIC_REDUCTION == 0)
      d_nsingle()++;
    else
      Kokkos::atomic_inc(&d_nsingle());

    // if surface chemistry defined, attempt reaction
    // reaction = 1 to N for which reaction took place, 0 for none
    // velreset = 1 if reaction reset post-collision velocity, else 0

    OnePartKK iorig;
    OnePartKK *jp = NULL;
    reaction = 0;
    int velreset = 0;

    if (REACT && isr >= 0) {
      if (ambi_flag || vibmode_flag) memcpy(&iorig,ip,sizeof(OnePartKK));

      int sr_type = KK_SR_TYPE(isr);
      int m = KK_SR_MAP(isr);

      if (sr_type == 0) {
        reaction = KK_SR_GLOBAL(m).
          react_kokkos<ATOMIC_REDUCTION>(ip,isurf,norm,jp,velreset,d_retry,d_nlocal);
      } else if (sr_type == 1) {
        reaction = KK_SR_PROB(m).
          react_kokkos<ATOMIC_REDUCTION>(ip,isurf,norm,jp,velreset,d_retry,d_nlocal);
      } else if (sr_type == 2) {
        reaction = KK_SR_ADSORB(m).
          react_kokkos<ATOMIC_REDUCTION>(ip,isurf,norm,jp,velreset,d_retry,d_nlocal);
      }

      if (reaction) {
        if (ATOMIC_REDUCTION == 0)
          d_nreact_one()++;
        else
          Kokkos::atomic_inc(&d_nreact_one());
      }
    }

    // set temperature of isurf if VARSURF or CUSTOM

    KK_FLOAT tsurf_local = static_cast<KK_FLOAT>(tsurf);
    if (persurf_temperature) {
      tsurf_local = d_t_persurf[isurf];
      if (tsurf_local <= static_cast<KK_FLOAT>(0.0)) Kokkos::abort("Surf_collide tsurf <= 0.0");
    }

    // TD reflection for each particle
    // only if SurfReact did not already reset velocities
    // also both particles need to trigger any fixes
    //   to update per-particle properties which depend on
    //   temperature of the particle, e.g. fix vibmode and fix ambipolar

    if (ip) {
      if (!velreset) td(ip,norm,tsurf_local);
      int i = ip - d_particles.data();
      if (ambi_flag)
        fix_ambi_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
      if (vibmode_flag)
        fix_vibmode_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
    }
    if (REACT && jp) {
      if (!velreset) td(jp,norm,tsurf_local);
      int j = jp - d_particles.data();
      if (ambi_flag)
        fix_ambi_kk_copy.obj.update_custom_kokkos(j,tsurf_local,tsurf_local,tsurf_local,vstream);
      if (vibmode_flag)
        fix_vibmode_kk_copy.obj.update_custom_kokkos(j,tsurf_local,tsurf_local,tsurf_local,vstream);
    }

    // call any fixes with a surf_react() method
    // they may reset j to -1, e.g. fix ambipolar
    //   in which case newly created j is deleted

    if (REACT && reaction && ambi_flag) {
      int i = -1;
      if (ip) i = ip - d_particles.data();
      int j = -1;
      if (jp) j = jp - d_particles.data();
      int j_orig = j;
      fix_ambi_kk_copy.obj.surf_react_kokkos(&iorig,i,j);
      if (jp && j < 0) {
        d_particles[j_orig].flag = PDISCARD;
        jp = NULL;
      }
    }

    return jp;
  };

 private:

  /* ----------------------------------------------------------------------
     TD (thermal desorption) reflection
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void td(OnePartKK *p, const KK_POS_FLOAT *norm, const KK_FLOAT twall) const
  {
    rand_type rand_gen = rand_pool.get_state();

    KK_FLOAT tangent1[3],tangent2[3];
    int ispecies = p->ispecies;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz);

    KK_FLOAT *v = p->v;
    KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));

    tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
    tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
    tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);

    if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
      tangent2[0] = static_cast<KK_FLOAT>(rand_gen.drand());
      tangent2[1] = static_cast<KK_FLOAT>(rand_gen.drand());
      tangent2[2] = static_cast<KK_FLOAT>(rand_gen.drand());
      MathExtraKokkos::cross3(norm,tangent2,tangent1);
    }

    MathExtraKokkos::norm3(tangent1);
    MathExtraKokkos::cross3(norm,tangent1,tangent2);

    KK_FLOAT mass = static_cast<KK_FLOAT>(d_species[ispecies].mass);
    KK_FLOAT E_i = static_cast<KK_FLOAT>(0.5) * mass * MathExtraKokkos::lensq3(v);

    KK_FLOAT E_t = boltz_kk * twall;
    if (bond_flag) E_t += static_cast<KK_FLOAT>(boltz*bond_trans);
    if (initen_flag) E_t += E_i*static_cast<KK_FLOAT>(initen_trans);

    KK_FLOAT E_n = E_t;
    if (barrier_flag) E_n += static_cast<KK_FLOAT>(boltz*barrier_val);

    KK_FLOAT vrm_n = Kokkos::sqrt(static_cast<KK_FLOAT>(2.0)*E_n / mass);
    KK_FLOAT vrm_t = Kokkos::sqrt(static_cast<KK_FLOAT>(2.0)*E_t / mass);
    KK_FLOAT vperp = vrm_n * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));

    KK_FLOAT theta = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rand_gen.drand());
    KK_FLOAT vtangent = vrm_t * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
    KK_FLOAT vtan1 = vtangent * Kokkos::sin(theta);
    KK_FLOAT vtan2 = vtangent * Kokkos::cos(theta);

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];

    KK_FLOAT twall_rot = twall;
    KK_FLOAT twall_vib = twall;

    if (bond_flag) {
      twall_rot += static_cast<KK_FLOAT>(bond_rot);
      twall_vib += static_cast<KK_FLOAT>(bond_vib);
    }

    if (initen_flag) {
      twall_rot += E_i*static_cast<KK_FLOAT>(initen_rot)/boltz_kk;
      twall_vib += E_i*static_cast<KK_FLOAT>(initen_vib)/boltz_kk;
    }

    p->erot = erot(ispecies,twall_rot,rand_gen,boltz);
    p->evib = evib(ispecies,twall_vib,rand_gen,boltz);

    rand_pool.free_state(rand_gen);
  }

  /* ----------------------------------------------------------------------
     generate random rotational energy for a particle
     only a function of species index and species properties
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT erot(int isp, KK_FLOAT temp_thermal, rand_type &rand_gen, double boltz) const  // KK_DOUBLE: host constant
  {
    KK_FLOAT eng,a,erm,b;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz);

    if (rotstyle == NONE) return 0.0;
    if (d_species[isp].rotdof < 2) return 0.0;

    if (rotstyle == DISCRETE && d_species[isp].rotdof == 2) {
      int irot = -Kokkos::log(drand_open(rand_gen)) * static_cast<double>(temp_thermal) /  // KK_DOUBLE: truncated to an integer level
        static_cast<double>(d_species[isp].rottemp[0]);  // KK_DOUBLE: truncated to an integer level
      eng = irot * boltz_kk * d_species[isp].rottemp[0];
    } else if (rotstyle == SMOOTH && d_species[isp].rotdof == 2) {
      eng = -Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))) * boltz_kk * temp_thermal;
    } else {
      a = static_cast<KK_FLOAT>(0.5)*d_species[isp].rotdof-static_cast<KK_FLOAT>(1.0);
      // candidate range must cover the tail of x^a*exp(-x) (mode a, mean a+1,
      // std dev sqrt(a+1)); scale the cut-off with dof rather than fixing it
      // at 10 kT, which is below the mean for large dof
      KK_FLOAT xmax = a + static_cast<KK_FLOAT>(1.0) + static_cast<KK_FLOAT>(9.0)*Kokkos::sqrt(a+static_cast<KK_FLOAT>(1.0));
      while (1) {
        erm = xmax*static_cast<KK_FLOAT>(rand_gen.drand());
        b = Kokkos::pow(erm/a,a) * Kokkos::exp(a-erm);
        if (b > static_cast<KK_FLOAT>(rand_gen.drand())) break;
      }
      eng = erm * boltz_kk * temp_thermal;
    }

   return eng;
  }

  /* ----------------------------------------------------------------------
     generate random vibrational energy for a particle
     only a function of species index and species properties
     index_vibmode = index of extra per-particle vibrational mode storage
       -1 if not defined for this model
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT evib(int isp, KK_FLOAT temp_thermal, rand_type &rand_gen, double boltz) const  // KK_DOUBLE: host constant
  {
    KK_FLOAT eng,a,erm,b;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz);

    if (vibstyle == NONE || d_species[isp].vibdof < 2) return 0.0;

    // for DISCRETE, only need set evib for vibdof = 2
    // mode levels and evib will be set by FixVibmode::update_custom()

    eng = 0.0;

    if (vibstyle == DISCRETE && d_species[isp].vibdof == 2) {
      int ivib = -Kokkos::log(drand_open(rand_gen)) * static_cast<double>(temp_thermal) /  // KK_DOUBLE: truncated to an integer level
        static_cast<double>(d_species[isp].vibtemp[0]);  // KK_DOUBLE: truncated to an integer level
      eng = ivib * boltz_kk * d_species[isp].vibtemp[0];
    } else if (vibstyle == SMOOTH || d_species[isp].vibdof >= 2) {
      if (d_species[isp].vibdof == 2)
        eng = -Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))) * boltz_kk * temp_thermal;
      else if (d_species[isp].vibdof > 2) {
        a = static_cast<KK_FLOAT>(0.5)*d_species[isp].vibdof-static_cast<KK_FLOAT>(1.);
        // candidate range must cover the tail of x^a*exp(-x) (mode a, mean a+1,
        // std dev sqrt(a+1)); scale the cut-off with dof rather than fixing it
        // at 10 kT, which is below the mean for large dof
        KK_FLOAT xmax = a + static_cast<KK_FLOAT>(1.0) + static_cast<KK_FLOAT>(9.0)*Kokkos::sqrt(a+static_cast<KK_FLOAT>(1.0));
        while (1) {
          erm = xmax*static_cast<KK_FLOAT>(rand_gen.drand());
          b = Kokkos::pow(erm/a,a) * Kokkos::exp(a-erm);
          if (b > static_cast<KK_FLOAT>(rand_gen.drand())) break;
        }
        eng = erm * boltz_kk * temp_thermal;
      }
    }

    return eng;
  }
};

}

#endif
#endif

/* ERROR/WARNING messages:

E: Illegal ... command

Self-explanatory.  Check the input script syntax and compare to the
documentation for the command.  You can use -echo screen as a
command-line option when running SPARTA to see the offending line.

*/
