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

SurfCollideStyle(impulsive/kk,SurfCollideImpulsiveKokkos)

#else

#ifndef SPARTA_SURF_COLLIDE_IMPULSIVE_KOKKOS_H
#define SPARTA_SURF_COLLIDE_IMPULSIVE_KOKKOS_H

#include "surf_collide_impulsive.h"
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

class SurfCollideImpulsiveKokkos : public SurfCollideImpulsive {
 public:

  enum{NONE,DISCRETE,SMOOTH};                              // several files
  enum{PKEEP,PINSERT,PDONE,PDISCARD,PENTRY,PEXIT,PSURF};   // several files

  SurfCollideImpulsiveKokkos(class SPARTA *, int, char **);
  SurfCollideImpulsiveKokkos(class SPARTA *);
  ~SurfCollideImpulsiveKokkos();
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

    // impulsive reflection for each particle
    // only if SurfReact did not already reset velocities
    // also both particles need to trigger any fixes
    //   to update per-particle properties which depend on
    //   temperature of the particle, e.g. fix vibmode and fix ambipolar

    if (ip) {
      if (!velreset) impulsive(ip,norm,tsurf_local);
      int i = ip - d_particles.data();
      if (ambi_flag)
        fix_ambi_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
      if (vibmode_flag)
        fix_vibmode_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
    }
    if (REACT && jp) {
      if (!velreset) impulsive(jp,norm,tsurf_local);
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
     impulsive reflection
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void impulsive(OnePartKK *p, const KK_POS_FLOAT *norm, const KK_FLOAT twall) const
  {
    rand_type rand_gen = rand_pool.get_state();

    KK_FLOAT tangent1[3],tangent2[3];
    int ispecies = p->ispecies;
    const KK_FLOAT theta_peak_kk = static_cast<KK_FLOAT>(theta_peak);
    const KK_FLOAT var_alpha_sq_kk = static_cast<KK_FLOAT>(var_alpha_sq);
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz);

    KK_FLOAT vperp, vtan1, vtan2;
    KK_FLOAT mass = static_cast<KK_FLOAT>(d_species[ispecies].mass);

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

    // compute final polar (theta) and azimuthal (phi) angles

    KK_FLOAT tan1 = MathExtraKokkos::dot3(v,tangent1);
    KK_FLOAT tan2 = MathExtraKokkos::dot3(v,tangent2);

    KK_FLOAT v_i_mag_sq = MathExtraKokkos::lensq3(v);
    KK_FLOAT E_i = static_cast<KK_FLOAT>(0.5) * mass * v_i_mag_sq;
    KK_FLOAT theta_i = Kokkos::acos(-dot/Kokkos::sqrt(v_i_mag_sq));
    KK_FLOAT phi_i = Kokkos::atan2(tan2,tan1);
    KK_FLOAT phi_peak = static_cast<KK_FLOAT>(MathConst::MY_2PI) - phi_i;

    KK_FLOAT theta_f, phi_f;
    KK_FLOAT P = 0.0;

    // theta_f calculation

    while (static_cast<KK_FLOAT>(drand_open(rand_gen)) > P) {
      theta_f = static_cast<KK_FLOAT>(MathConst::MY_PI2) * static_cast<KK_FLOAT>(rand_gen.drand());
      P = Kokkos::pow(Kokkos::cos( theta_f - theta_peak_kk ),static_cast<KK_FLOAT>(cos_theta_pow)) * Kokkos::sin(theta_f);
      if (double_flag) {
        if (theta_f > theta_peak_kk)
          P = Kokkos::pow(Kokkos::cos( theta_f - theta_peak_kk ),static_cast<KK_FLOAT>(cos_theta_pow_2)) * Kokkos::sin(theta_f);
      }

      if (step_flag) {
        KK_FLOAT func_step = 0.0;
        KK_FLOAT tan_theta = Kokkos::tan(theta_f);
        KK_FLOAT cotangent = static_cast<KK_FLOAT>(1.0)/tan_theta;
        if (cotangent > static_cast<KK_FLOAT>(step_size)) func_step = 1 - static_cast<KK_FLOAT>(step_size)*tan_theta;
        P *= func_step;
      }
    }

    // phi_f calculations

    P = 0.0;
    while (static_cast<KK_FLOAT>(drand_open(rand_gen)) > P) {
      phi_f = phi_peak + static_cast<KK_FLOAT>(MathConst::MY_PI) * (2*static_cast<KK_FLOAT>(rand_gen.drand()) - 1);
      P = Kokkos::pow(Kokkos::cos( static_cast<KK_FLOAT>(0.5)*(phi_f - phi_peak) ),static_cast<KK_FLOAT>(cos_phi_pow));
    }

    if (phi_f > static_cast<KK_FLOAT>(MathConst::MY_PI)) phi_f -= static_cast<KK_FLOAT>(MathConst::MY_2PI);
    else if (phi_f < -static_cast<KK_FLOAT>(MathConst::MY_PI)) phi_f += static_cast<KK_FLOAT>(MathConst::MY_2PI);

    KK_FLOAT v_f_avg = 0.0;
    if (softsphere_flag) {
      KK_FLOAT mu = static_cast<KK_FLOAT>(d_species[ispecies].molwt/eff_mass);
      KK_FLOAT cos_khi = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_PI) - theta_i - theta_f);
      KK_FLOAT sin_khi_sq = 1 - cos_khi*cos_khi;
      KK_FLOAT dE, E_f_avg;

      dE = 2*mu/((mu+1)*(mu+1)) *
        (1 + mu*sin_khi_sq + static_cast<KK_FLOAT>(eng_ratio)*(mu+1)/(2*mu) -
         cos_khi*Kokkos::sqrt(1 - mu*mu*sin_khi_sq - static_cast<KK_FLOAT>(eng_ratio)*(mu + 1)));
      E_f_avg = E_i * (1 - dE);
      v_f_avg = var_alpha_sq_kk * Kokkos::sqrt(mass/(2*E_f_avg)) *
        (2*E_f_avg/(mass*var_alpha_sq_kk) - 1);
    } else {
      v_f_avg = static_cast<KK_FLOAT>(u0_a)*twall + static_cast<KK_FLOAT>(u0_b);
    }

    KK_FLOAT v_f_max = static_cast<KK_FLOAT>(0.5) * (v_f_avg + Kokkos::sqrt(v_f_avg*v_f_avg + 6*var_alpha_sq_kk));
    KK_FLOAT f_max = v_f_max*v_f_max*v_f_max *
      Kokkos::exp(-(v_f_max - v_f_avg) * (v_f_max - v_f_avg)/(var_alpha_sq_kk));

    KK_FLOAT v_f_mag;
    P = 0.0;
    while (static_cast<KK_FLOAT>(drand_open(rand_gen)) > P) {
      v_f_mag = v_f_max + 3 * static_cast<KK_FLOAT>(var_alpha) * ( 2 * static_cast<KK_FLOAT>(rand_gen.drand()) - 1 );
      P = v_f_mag*v_f_mag*v_f_mag/(f_max) *
        Kokkos::exp(-(v_f_mag - v_f_avg)*(v_f_mag - v_f_avg)/(var_alpha_sq_kk));
    }

    vperp = v_f_mag * Kokkos::cos(theta_f);
    vtan1 = v_f_mag * Kokkos::sin(theta_f) * Kokkos::cos(phi_f);
    vtan2 = v_f_mag * Kokkos::sin(theta_f) * Kokkos::sin(phi_f);

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];

    if (intenergy_flag) {
      KK_FLOAT E_f = static_cast<KK_FLOAT>(0.5) * mass * v_f_mag * v_f_mag;
      KK_FLOAT extra_energy = E_i - E_f;

      // rotational component

      if (rotstyle == NONE || d_species[ispecies].rotdof < 2) p->erot = 0.0;
      else {
        p->erot += static_cast<KK_FLOAT>(rot_frac)*extra_energy;
        if (p->erot < static_cast<KK_FLOAT>(0.0)) p->erot = 0.0;
      }

      // vibrational component

      int vibdof = d_species[ispecies].vibdof;

      if (vibstyle == NONE || vibdof < 2) {
        p->evib = 0.0;
      } else {
        const KK_FLOAT *vibtemp = d_species[ispecies].vibtemp;
        KK_FLOAT evib_val = p->evib + static_cast<KK_FLOAT>(vib_frac)*extra_energy;
        if (evib_val < static_cast<KK_FLOAT>(0.0)) evib_val = 0.0;

        if (vibstyle == SMOOTH) {
          p->evib = evib_val;
        } else if (vibdof == 2) {
          int ivib =  static_cast<double>(evib_val) / (boltz*static_cast<double>(vibtemp[0]));  // KK_DOUBLE: truncated to an integer level
          p->evib = ivib * boltz_kk * vibtemp[0];
        } else {
          // vibmode degeneracies are expanded into individual oscillators at
          // setup time (see Particle::add_species), so nvibmode already counts
          // every oscillator and each has an implicit degeneracy of 1
          int nvibmode = d_species[ispecies].nvibmode;
          KK_FLOAT tot_temp=0.0;
          KK_FLOAT evib_sum = 0.0;

          for (int imode=0; imode<nvibmode; imode++)
            tot_temp += vibtemp[imode];

          for (int imode=0; imode<nvibmode; imode++) {
            int ivib = static_cast<double>(evib_val) / (boltz*static_cast<double>(tot_temp));  // KK_DOUBLE: truncated to an integer level
            evib_sum += ivib * boltz_kk * vibtemp[imode];
          }

          p->evib = evib_sum;
        }
      }
    }

    rand_pool.free_state(rand_gen);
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
