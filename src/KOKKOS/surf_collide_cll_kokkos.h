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

SurfCollideStyle(cll/kk,SurfCollideCLLKokkos)

#else

#ifndef SPARTA_SURF_COLLIDE_CLL_KOKKOS_H
#define SPARTA_SURF_COLLIDE_CLL_KOKKOS_H

#include "surf_collide_cll.h"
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

class SurfCollideCLLKokkos : public SurfCollideCLL {
 public:

  enum{NONE,DISCRETE,SMOOTH};                              // several files
  enum{PKEEP,PINSERT,PDONE,PDISCARD,PENTRY,PEXIT,PSURF};   // several files

  SurfCollideCLLKokkos(class SPARTA *, int, char **);
  SurfCollideCLLKokkos(class SPARTA *);
  ~SurfCollideCLLKokkos();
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

    // CLL reflection for each particle
    // only if SurfReact did not already reset velocities
    // also both particles need to trigger any fixes
    //   to update per-particle properties which depend on
    //   temperature of the particle, e.g. fix vibmode and fix ambipolar

    if (ip) {
      if (!velreset) cll(ip,norm,tsurf_local);
      int i = ip - d_particles.data();
      if (ambi_flag)
        fix_ambi_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
      if (vibmode_flag)
        fix_vibmode_kk_copy.obj.update_custom_kokkos(i,tsurf_local,tsurf_local,tsurf_local,vstream);
    }
    if (REACT && jp) {
      if (!velreset) cll(jp,norm,tsurf_local);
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
     cll reflection
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void cll(OnePartKK *p, const KK_POS_FLOAT *norm, const KK_FLOAT twall) const
  {
    rand_type rand_gen = rand_pool.get_state();
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz);
    const KK_FLOAT acc_n_kk = static_cast<KK_FLOAT>(acc_n);
    const KK_FLOAT acc_t_kk = static_cast<KK_FLOAT>(acc_t);
    const KK_FLOAT acc_rot_kk = static_cast<KK_FLOAT>(acc_rot);
    const KK_FLOAT acc_vib_kk = static_cast<KK_FLOAT>(acc_vib);
    const KK_FLOAT eccen_kk = static_cast<KK_FLOAT>(eccen);

    KK_FLOAT tangent1[3],tangent2[3];
    int ispecies = p->ispecies;
    KK_FLOAT beta_un,normalized_distbn_fn;

    KK_FLOAT *v = p->v;
    KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));
    KK_FLOAT vrm, vperp, vtan1, vtan2;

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

    KK_FLOAT tan1 = MathExtraKokkos::dot3(v,tangent1);

    vrm = static_cast<KK_FLOAT>(Kokkos::sqrt(static_cast<double>(2.0)*boltz *  // KK_DOUBLE: mass is double
      static_cast<double>(twall) / d_species[ispecies].mass));  // KK_DOUBLE: mass is double

    // CLL model normal velocity

    KK_FLOAT r_1 = Kokkos::sqrt(-acc_n_kk*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
    KK_FLOAT theta_1 = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rand_gen.drand());
    KK_FLOAT dot_norm = dot/vrm * Kokkos::sqrt(1-acc_n_kk);
    vperp = vrm * Kokkos::sqrt(r_1*r_1 + dot_norm*dot_norm + 2*r_1*dot_norm*Kokkos::cos(theta_1));

    // CLL model tangential velocities

    KK_FLOAT r_2 = Kokkos::sqrt(-acc_t_kk*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
    KK_FLOAT theta_2 = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rand_gen.drand());
    KK_FLOAT vtangent = tan1/vrm * Kokkos::sqrt(1-acc_t_kk);
    vtan1 = vrm * (vtangent + r_2*Kokkos::cos(theta_2));
    vtan2 = vrm * r_2 * Kokkos::sin(theta_2);

    // partial keyword
    // incomplete energy accommodation with partial/fully diffuse scattering
    // adjust the final angle of the particle while keeping
    //   the velocity magnitude or speed according to CLL scattering

    if (pflag) {
      KK_FLOAT tan2 = MathExtraKokkos::dot3(v,tangent2);
      KK_FLOAT phi_i, psi_i, theta_f, phi_f, psi_f, cos_beta;

      psi_i = Kokkos::acos(dot*dot/MathExtraKokkos::lensq3(v));
      phi_i = Kokkos::atan2(tan2,tan1);

      KK_FLOAT v_mag = Kokkos::sqrt(vperp*vperp + vtan1*vtan1 + vtan2*vtan2);

      KK_FLOAT P = 0;
      while (static_cast<KK_FLOAT>(drand_open(rand_gen)) > P) {
        phi_f = static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rand_gen.drand());
        psi_f = static_cast<KK_FLOAT>(Kokkos::acos(static_cast<double>(1.0) -  // KK_DOUBLE: 1 - drand()
          static_cast<double>(rand_gen.drand())));  // KK_DOUBLE: 1 - drand() can round to 0 in float
        cos_beta =  Kokkos::cos(psi_i)*Kokkos::cos(psi_f) +
          Kokkos::sin(psi_i)*Kokkos::sin(psi_f)*Kokkos::cos(phi_i - phi_f);
        P = (1-eccen_kk)/(1-eccen_kk*cos_beta);
      }

      theta_f = Kokkos::acos(Kokkos::sqrt(Kokkos::cos(psi_f)));

      vperp = v_mag * Kokkos::cos(theta_f);
      vtan1 = v_mag * Kokkos::sin(theta_f) * Kokkos::cos(phi_f);
      vtan2 = v_mag * Kokkos::sin(theta_f) * Kokkos::sin(phi_f);
    }

    // add in translation or rotation vector if specified
    // only keep portion of vector tangential to surface element

    if (trflag) {
      KK_FLOAT vxdelta,vydelta,vzdelta;
      if (tflag) {
        vxdelta = static_cast<KK_FLOAT>(vx); vydelta = static_cast<KK_FLOAT>(vy); vzdelta = static_cast<KK_FLOAT>(vz);
        KK_FLOAT dot = vxdelta*static_cast<KK_FLOAT>(norm[0]) + vydelta*static_cast<KK_FLOAT>(norm[1]) +
          vzdelta*static_cast<KK_FLOAT>(norm[2]);

        if (Kokkos::fabs(dot) > static_cast<KK_FLOAT>(0.001)) {
          dot /= vrm;
          do {
            do {
              beta_un = (static_cast<KK_FLOAT>(6.0)*static_cast<KK_FLOAT>(rand_gen.drand()) - static_cast<KK_FLOAT>(3.0));
            } while (beta_un + dot < static_cast<KK_FLOAT>(0.0));
            normalized_distbn_fn = static_cast<KK_FLOAT>(2.0) * (beta_un + dot) /
              (dot + Kokkos::sqrt(dot*dot + static_cast<KK_FLOAT>(2.0))) *
              Kokkos::exp(static_cast<KK_FLOAT>(0.5) + (static_cast<KK_FLOAT>(0.5)*dot)*(dot-Kokkos::sqrt(dot*dot + static_cast<KK_FLOAT>(2.0))) - beta_un*beta_un);
          } while (normalized_distbn_fn < static_cast<KK_FLOAT>(rand_gen.drand()));
          vperp = beta_un*vrm;
        }

      } else {
        KK_POS_FLOAT *x = p->x;
        const KK_FLOAT wx_kk = static_cast<KK_FLOAT>(wx);
        const KK_FLOAT wy_kk = static_cast<KK_FLOAT>(wy);
        const KK_FLOAT wz_kk = static_cast<KK_FLOAT>(wz);
        const KK_POS_FLOAT px_kk = static_cast<KK_POS_FLOAT>(px);
        const KK_POS_FLOAT py_kk = static_cast<KK_POS_FLOAT>(py);
        const KK_POS_FLOAT pz_kk = static_cast<KK_POS_FLOAT>(pz);
        vxdelta = wy_kk*static_cast<KK_FLOAT>(x[2]-pz_kk) - wz_kk*static_cast<KK_FLOAT>(x[1]-py_kk);
        vydelta = wz_kk*static_cast<KK_FLOAT>(x[0]-px_kk) - wx_kk*static_cast<KK_FLOAT>(x[2]-pz_kk);
        vzdelta = wx_kk*static_cast<KK_FLOAT>(x[1]-py_kk) - wy_kk*static_cast<KK_FLOAT>(x[0]-px_kk);
        KK_FLOAT dot = vxdelta*static_cast<KK_FLOAT>(norm[0]) + vydelta*static_cast<KK_FLOAT>(norm[1]) +
          vzdelta*static_cast<KK_FLOAT>(norm[2]);
        vxdelta -= dot*static_cast<KK_FLOAT>(norm[0]);
        vydelta -= dot*static_cast<KK_FLOAT>(norm[1]);
        vzdelta -= dot*static_cast<KK_FLOAT>(norm[2]);
      }

      v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0] + vxdelta;
      v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1] + vydelta;
      v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2] + vzdelta;

    // no translation or rotation

    } else {
      v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
      v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
      v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];
    }

    // rotational component

    if (rotstyle == NONE || d_species[ispecies].rotdof < 2) p->erot = 0.0;

    else {
      KK_FLOAT erot_mag = Kokkos::sqrt(p->erot*(1-acc_rot_kk)/(boltz_kk*twall));

      KK_FLOAT r_rot,cos_theta_rot,A_rot,X_rot;
      if (d_species[ispecies].rotdof == 2) {
        r_rot = Kokkos::sqrt(-acc_rot_kk*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
        cos_theta_rot = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rand_gen.drand()));
      }
      else if (d_species[ispecies].rotdof > 2) {
        A_rot = 0;
        while (A_rot < static_cast<KK_FLOAT>(rand_gen.drand())) {
          X_rot = 4*static_cast<KK_FLOAT>(rand_gen.drand());
          A_rot = static_cast<KK_FLOAT>(2.71828182845904523536028747)*X_rot*X_rot*Kokkos::exp(-X_rot*X_rot);
        }
        r_rot = Kokkos::sqrt(acc_rot_kk)*X_rot;
        cos_theta_rot = 2*static_cast<KK_FLOAT>(rand_gen.drand()) - 1;
      }

      p->erot = boltz_kk * twall *
        (r_rot*r_rot + erot_mag*erot_mag + 2*r_rot*erot_mag*cos_theta_rot);
      }

    // vibrational component

    int vibdof = d_species[ispecies].vibdof;
    KK_FLOAT r_vib, cos_theta_vib, A_vib, X_vib, evib_mag, evib_val;

    if (vibstyle == NONE || vibdof < 2)
      p->evib = 0.0;

    else if (vibstyle == DISCRETE && vibdof == 2) {
      // evib_star = random energy within the incident vibrational level,
      //   Boltzmann distributed at twall over [0,k*vibtemp)

      KK_FLOAT evib_star = static_cast<KK_FLOAT>(
        -Kokkos::log(static_cast<double>(1.0) - static_cast<double>(rand_gen.drand()) *  // KK_DOUBLE: 1 - drand()
             (static_cast<double>(1.0) -  // KK_DOUBLE: 1 - drand() can round in float
              static_cast<double>(Kokkos::exp(-d_species[ispecies].vibtemp[0]/twall)))) *  // KK_DOUBLE: 1 - drand()
        boltz * static_cast<double>(twall));  // KK_DOUBLE: 1 - drand() can round in float
      evib_val = p->evib + evib_star;
      evib_mag = Kokkos::sqrt(evib_val*(1-acc_vib_kk)/(boltz_kk*twall));
      r_vib = Kokkos::sqrt(-acc_vib_kk*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
      cos_theta_vib = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rand_gen.drand()));
      evib_val = boltz_kk * twall *
        (r_vib*r_vib + evib_mag*evib_mag + 2*r_vib*evib_mag*cos_theta_vib);
      int ivib =  static_cast<double>(evib_val) /  // KK_DOUBLE: truncated to an integer level
        (boltz*static_cast<double>(d_species[ispecies].vibtemp[0]));  // KK_DOUBLE: truncated to an integer level
      p->evib = ivib * boltz_kk * d_species[ispecies].vibtemp[0];
    }

    else if (vibstyle == SMOOTH || vibdof >= 2) {
      evib_mag = Kokkos::sqrt(p->evib*(1-acc_vib_kk)/(boltz_kk*twall));
      if (vibdof == 2) {
        r_vib = Kokkos::sqrt(-acc_vib_kk*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
        cos_theta_vib = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rand_gen.drand()));
      } else if (vibdof > 2) {
        A_vib = 0;
        while (A_vib < static_cast<KK_FLOAT>(rand_gen.drand())) {
          X_vib = 4*static_cast<KK_FLOAT>(rand_gen.drand());
          A_vib = static_cast<KK_FLOAT>(2.71828182845904523536028747)*X_vib*X_vib*Kokkos::exp(-X_vib*X_vib);
        }
        r_vib = Kokkos::sqrt(acc_vib_kk)*X_vib;
        cos_theta_vib = 2*static_cast<KK_FLOAT>(rand_gen.drand()) - 1;
      }

      p->evib = boltz_kk * twall *
        (r_vib*r_vib + evib_mag*evib_mag + 2*r_vib*evib_mag*cos_theta_vib);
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
