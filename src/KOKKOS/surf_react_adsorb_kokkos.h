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

#ifdef SURF_REACT_CLASS

SurfReactStyle(adsorb/kk,SurfReactAdsorbKokkos)

#else

#ifndef SPARTA_SURF_REACT_ADSORB_KOKKOS_H
#define SPARTA_SURF_REACT_ADSORB_KOKKOS_H

#include "surf_react_adsorb.h"
#include "kokkos_type.h"
#include "math_extra_kokkos.h"
#include "math_const.h"
#include "rand_pool_wrap.h"
#include "Kokkos_Random.hpp"
#include "particle_kokkos.h"

namespace SPARTA_NS {

// must match enums in surf_react_adsorb.cpp

namespace SRA_KK {
  enum{DISSOCIATION,EXCHANGE,RECOMBINATION,AA,DA,LH1,LH3,CD,ER,CI};
  enum{FACE,SURF};
  enum{NOMODEL,SPECULAR,DIFFUSE,ADIABATIC,CLL,TD,IMPULSIVE,MAXMODELS};
  enum{SIMPLE,ARRHENIUS};
  enum{NONE,DISCRETE,SMOOTH};   // rotstyle/vibstyle, must match collide.h
}

#define SRA_KK_MAXREACTANT 5
#define SRA_KK_MAXPRODUCT 5
#define SRA_KK_MAXCOEFF 4
#define SRA_KK_MAXMODELS 7        // = MAXMODELS
#define SRA_KK_MAXCMCOEFF 11      // max cmodel coeffs (impulsive)
#define SRA_KK_MAXCMFLAG 4        // max cmodel flags (impulsive)

// react_kokkos() needs one scratch probability per GS reaction the incident
//   species takes part in.  Two representations, selected by
//   SPARTA_KOKKOS_FIXED_LISTS (see kokkos_type.h):
//   - default: a runtime-sized device buffer, one row per concurrent thread,
//     with the row claimed by a UniqueToken for the duration of the call.
//     No cap on the number of GS reactions a species may appear in.
//   - SPARTA_KOKKOS_FIXED_LISTS: the original per-thread stack array, capped
//     at SRA_KK_MAXPERSPECIES entries and rejected at init above that.
// Unlike the tally-compute lists, this buffer sits in the inner loop of a
//   per-particle kernel: the stack array is small enough to be kept in
//   registers, while the device buffer is a global memory round trip plus an
//   acquire/release pair on every surf collision, and its footprint is
//   concurrency*nmax doubles.  The buffer may well be the slower of the two on
//   an accelerator; neither has been measured there.  Both are kept so the two
//   can be compared on real hardware by rebuilding with
//   -DSPARTA_KOKKOS_FIXED_LISTS, rather than by reverting commits.

#ifdef SPARTA_KOKKOS_FIXED_LISTS
#define SRA_KK_MAXPERSPECIES 16   // max GS reactions a single species can be in
#endif

class SurfReactAdsorbKokkos : public SurfReactAdsorb {
 public:
  SurfReactAdsorbKokkos(class SPARTA *, int, char **);
  SurfReactAdsorbKokkos(class SPARTA *);
  ~SurfReactAdsorbKokkos();
  void init();
  void grid_changed() override;
  void tally_reset();
  void tally_update();

  void pre_react();
  void post_react();
  void backup();
  void restore();

 private:
  // flattened GS reaction tables (indexed by reaction j in 0..nlist_gs)

  DAT::t_int_1d d_reactions_n;       // # of GS reactions for each species
  DAT::t_int_2d d_list;              // per-species list of reaction indices

  // per-thread scratch for the probability list react_kokkos() builds (see
  //   the SRA_KK_MAXPERSPECIES comment above).  react_kokkos() is called once
  //   per particle from the surf collide kernels, not once per cell, so there
  //   is no small stable index to key the scratch on -- a per-particle buffer
  //   would be nlocal x nmax -- and the row is claimed with a UniqueToken
  //   instead, held for exactly as long as the RNG state is.
  // Both members are used from a const KOKKOS_INLINE_FUNCTION: UniqueToken's
  //   acquire()/release()/size() are const, and a View hands out a writable
  //   reference through a const object, so neither needs to be mutable.
  // KKCopy::copy() blits this class into the surf collide functors, so the
  //   token is memcpy'd rather than copy constructed.  That is safe for the
  //   Global scope token for the same reason it is safe for the Views: the
  //   lock array it references is a Kokkos owned singleton that outlives every
  //   blitted copy (it is released in Kokkos::finalize, after SPARTA has
  //   deleted its styles).
  // The element type is double rather than a KK precision type on
  //   purpose: the host react() sums these probabilities in double, in
  //   every KOKKOS_PREC mode.

#ifndef SPARTA_KOKKOS_FIXED_LISTS
  typedef Kokkos::Experimental::UniqueToken<
    DeviceType,Kokkos::Experimental::UniqueTokenScope::Global> sra_token_type;
  sra_token_type prob_token;
  Kokkos::View<double**,DeviceType> d_prob;   // [prob_token.size()][nmax]

  // default layout, i.e. LayoutLeft on a GPU: consecutive threads then hold
  //   consecutive doubles for a given i, so the row access coalesces

#define SRA_KK_PROB(i) d_prob(tid,i)
#define SRA_KK_PROB_RELEASE() prob_token.release(tid)
#else
#define SRA_KK_PROB(i) prob_value[i]
#define SRA_KK_PROB_RELEASE() ((void) 0)
#endif

  DAT::t_int_1d d_type;              // reaction type (DISSOCIATION,...)
  DAT::t_int_1d d_style;             // SIMPLE or ARRHENIUS
  DAT::t_kkfloat_1d d_kreact;          // precomputed rate coefficient
  DAT::t_int_1d d_kisliuk_flag;
  DAT::t_kkfloat_2d d_kisliuk;         // [j][3]
  DAT::t_int_1d d_energy_flag;
  DAT::t_kkfloat_2d d_energy;          // [j][2]
  DAT::t_kkfloat_2d d_coeff;           // [j][MAXCOEFF]
  DAT::t_int_1d d_nreactant,d_nproduct;
  DAT::t_int_1d d_nprod_g,d_nprod_g_tot;
  DAT::t_int_1d d_cmodel_ip,d_cmodel_jp;

  DAT::t_int_2d d_rstate,d_rpart,d_rstoich,d_rad;   // reactant slots [j][MAXREACTANT]
  DAT::t_int_2d d_pstate,d_ppart,d_pstoich,d_pad;   // product slots [j][MAXPRODUCT]
  DAT::t_int_2d d_products;                         // product species indices

  // per-state-slot data: FACE mode => 6 box faces; SURF mode => nlocal+nghost surfs

  int nstate_;                             // # of state slots (nface or nall)
  int state_synced_to_device;              // 1 if d_*_state matches host state;
                                           //   host state only changes on sync
                                           //   steps, so the H2D copy in
                                           //   pre_react() can be skipped otherwise
  DAT::t_int_1d d_total_state;             // [nstate]
  DAT::t_kkfloat_1d d_area,d_weight;         // [nstate]
  DAT::t_int_2d d_species_state;           // [nstate][nspecies_surf]
  DAT::t_int_2d d_species_delta;           // [nstate][nspecies_surf] (atomic)

  DAT::tdual_int_2d k_species_delta;

  DAT::tdual_int_1d k_mark;                // [nstate] reacted-surf mark (SURF)
  DAT::t_int_1d d_mark;

  double fnum_;        // update->fnum, set in pre_react

  // post-reaction collision model (cmodel) state for bit-exact device scatter
  // per-reaction flattened cmodel coeffs/flags (ip and jp), plus collide
  //   rot/vib styles and boltz captured in pre_react

  DAT::t_int_2d d_cmip_flags,d_cmjp_flags;     // [nr][MAXCMFLAG]
  DAT::t_kkfloat_2d d_cmip_coeffs,d_cmjp_coeffs; // [nr][MAXCMCOEFF]
  double boltz_;
  int rotstyle_,vibstyle_;

  // one RNG per cmodel type, wrapping that cmodel's RanKnuth, so device
  //   scatter draws match the host wrapper bit-for-bit (EXACT serial)

  RandPoolWrap *cmodel_pool[SRA_KK_MAXMODELS];
#ifdef SPARTA_KOKKOS_EXACT
  RandWrap d_cmodel_rand[SRA_KK_MAXMODELS];
#endif

  void init_reactions_gs_kokkos();
  void init_cmodels_kokkos();
  void alloc_state_kokkos(int);

#ifndef SPARTA_KOKKOS_EXACT
  Kokkos::Random_XorShift64_Pool<DeviceType> rand_pool;
  typedef typename Kokkos::Random_XorShift64_Pool<DeviceType>::generator_type rand_type;
#else
  RandPoolWrap rand_pool;
  typedef RandWrap rand_type;
#endif

  RanKnuth* random_backup;
  RanKnuth* cmodel_random_backup[SRA_KK_MAXMODELS];

  // snapshots for the react/retry rollback path (backup()/restore());
  //   d_species_delta and d_mark accumulate across steps until a sync step,
  //   so restore() must reset them to the pre-move values, not zero

  DAT::t_int_scalar d_nsingle_backup;
  DAT::t_bigint_1d d_tally_single_backup;
  DAT::t_int_2d d_species_delta_backup;
  DAT::t_int_1d d_mark_backup;

  // nsingle stays int, matching SurfReact::nsingle; the per-reaction tallies
  //   mirror bigint SurfReact::tally_single[], which can exceed 2^31 in one
  //   step at large per-proc particle counts

  DAT::tdual_int_scalar k_nsingle;
  DAT::tdual_bigint_1d k_tally_single;
  DAT::t_int_scalar d_nsingle;
  DAT::t_bigint_1d d_tally_single;
  HAT::t_int_scalar h_nsingle;
  HAT::t_bigint_1d h_tally_single;

  t_particle_1d d_particles;
  t_species_1d d_species;

 public:

  /* ----------------------------------------------------------------------
     select GS surface reaction to perform for particle IP on box face
     mirrors SurfReactAdsorb::react() for mode == FACE, gsflag == 1
     return reaction 1 to N, 0 = no reaction
     only reaction types/cmodels validated at init are reachable here
  ------------------------------------------------------------------------- */

  template<int ATOMIC_REDUCTION>
  KOKKOS_INLINE_FUNCTION
  int react_kokkos(OnePartKK *&ip, int isurf, const KK_POS_FLOAT *norm,
                   OnePartKK *&jp, int &velreset,
                   const DAT::t_int_scalar &d_retry,
                   const DAT::t_int_scalar &d_nlocal) const
  {
    // FACE: convert negative face code to 0..5; SURF: use local surf index

    int idx;
    if (mode == SRA_KK::FACE) idx = -(isurf+1);
    else idx = isurf;

    // guard the mode/index mismatch the CPU react() catches with error->one
    //   (adsorb surf model on a box face, or face model on a surf element);
    //   without this an out-of-range idx silently indexes d_area/d_weight etc.

    if (idx < 0 || idx >= nstate_)
      Kokkos::abort("Surf_react adsorb model applied to the wrong boundary type "
                    "(face model on surfs or surf model on box faces)");

    int n = d_reactions_n[ip->ispecies];
    if (n == 0) return 0;

    double fnum = fnum_;  // KK_DOUBLE: precision_map.json keep_double_identifiers
    bigint maxstick = Kokkos::ceil(max_cover*static_cast<double>(d_area[idx]) /  // KK_DOUBLE: integer site count
      (fnum*static_cast<double>(d_weight[idx])));  // KK_DOUBLE: integer site count
    KK_FLOAT factor = static_cast<KK_FLOAT>(fnum * static_cast<double>(d_weight[idx]) /  // KK_DOUBLE: fnum is double
      static_cast<double>(d_area[idx]));  // KK_DOUBLE: fnum is double
    KK_FLOAT ms_inv = factor / static_cast<KK_FLOAT>(max_cover);
    const KK_FLOAT twall_kk = static_cast<KK_FLOAT>(twall);

    // claim the scratch row before the RNG state is drawn, and release it
    //   after the RNG state is freed, so the two nest on every exit path

#ifdef SPARTA_KOKKOS_FIXED_LISTS
    KK_FLOAT prob_value[SRA_KK_MAXPERSPECIES];
#else
    const int tid = prob_token.acquire();
#endif

    KK_FLOAT sum_prob = 0.0;
    KK_FLOAT scatter_prob = 0.0, correction = 1.0;

    rand_type rand_gen = rand_pool.get_state();

    for (int i = 0; i < n; i++) {
      int j = d_list(ip->ispecies,i);

      // coeff_val is per reaction, as in SurfReactAdsorb::react()

      int coeff_val = 1;
      if (d_style(j) == SRA_KK::ARRHENIUS) coeff_val = 3;

      KK_FLOAT surf_cover,S_theta,K_ads;

      switch (d_type(j)) {
      case SRA_KK::DISSOCIATION:
      case SRA_KK::EXCHANGE:
      case SRA_KK::RECOMBINATION:
        SRA_KK_PROB(i) = static_cast<double>(d_kreact(j));  // KK_DOUBLE: d_prob is double
        break;

      case SRA_KK::AA:
      case SRA_KK::DA:
      case SRA_KK::LH1:
      case SRA_KK::LH3:
      case SRA_KK::CD:
        // adsorption events accumulate in species_delta against the coverage
        //   stored at the last sync, so one Nsync window can fold in more
        //   adsorbate than the surf has sites for; clamp the coverage at full
        //   or (1-surf_cover) goes negative and all chemistry dies (see the
        //   matching clamp in SurfReactAdsorb::react())

        surf_cover = MIN(d_total_state[idx] * ms_inv, static_cast<KK_FLOAT>(1.0));
        S_theta = 0.0;
        if (d_kisliuk_flag(j)) {
          K_ads = d_kisliuk(j,0) * Kokkos::pow(twall_kk,d_kisliuk(j,1)) *
            Kokkos::exp(-d_kisliuk(j,2)/twall_kk);
          if (surf_cover < 1)
            S_theta = Kokkos::pow((1 - surf_cover) /
                          (1 - surf_cover + K_ads*surf_cover),d_coeff(j,coeff_val));
        } else {
          S_theta = Kokkos::pow((1-surf_cover),d_coeff(j,coeff_val));
        }
        SRA_KK_PROB(i) = static_cast<double>(d_kreact(j)*S_theta);  // KK_DOUBLE: d_prob is double
        break;

      case SRA_KK::ER:
        {
          KK_FLOAT dot = 2.0;
          if (d_nreactant(j) == 1)
            // empty-site count clamped at zero for the same reason the
            //   coverage is clamped at full above

            SRA_KK_PROB(i) = static_cast<double>(2.0) * static_cast<double>(d_kreact(j)) *  // KK_DOUBLE: d_prob is double
              MAX(maxstick - (bigint) d_total_state[idx],(bigint) 0) * static_cast<double>(ms_inv) /  // KK_DOUBLE: d_prob is double
              static_cast<double>(Kokkos::fabs(dot));  // KK_DOUBLE: d_prob is double
          else
            SRA_KK_PROB(i) = static_cast<double>(static_cast<KK_FLOAT>(2.0) * d_kreact(j) /  // KK_DOUBLE: d_prob is double
              Kokkos::fabs(dot));
          break;
        }

      case SRA_KK::CI:
        SRA_KK_PROB(i) = static_cast<double>(d_kreact(j));  // KK_DOUBLE: d_prob is double
        if (d_energy_flag(j)) {
          KK_FLOAT *v = ip->v;
          KK_FLOAT dot = v[0]*static_cast<KK_FLOAT>(norm[0])+v[1]*static_cast<KK_FLOAT>(norm[1])+
            v[2]*static_cast<KK_FLOAT>(norm[2]);
          KK_FLOAT vmag_sq = v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
          KK_FLOAT E_i = static_cast<KK_FLOAT>(static_cast<double>(0.5) * d_species[ip->ispecies].mass *  // KK_DOUBLE: mass is double
            static_cast<double>(vmag_sq));  // KK_DOUBLE: mass is double
          KK_FLOAT cos_theta = Kokkos::fabs(dot) / Kokkos::sqrt(vmag_sq);
          SRA_KK_PROB(i) *= static_cast<double>(Kokkos::pow(E_i,d_energy(j,0)) *  // KK_DOUBLE: d_prob is double
            Kokkos::pow(cos_theta,d_energy(j,1)));
        }
        break;
      }

      for (int k = 1; k < d_nreactant(j); k++) {
        if (d_rstate(j,k) == 's') {
          if (d_rpart(j,k) == 0)
            SRA_KK_PROB(i) *= static_cast<double>(stoich_pow_kk(d_total_state[idx],d_rstoich(j,k))) *  // KK_DOUBLE: d_prob is double
              Kokkos::pow(static_cast<double>(ms_inv),d_rstoich(j,k));  // KK_DOUBLE: d_prob is double
          else
            SRA_KK_PROB(i) *= static_cast<double>(stoich_pow_kk(d_species_state(idx,d_rad(j,k)),  // KK_DOUBLE: d_prob is double
                                             d_rstoich(j,k))) *
              Kokkos::pow(static_cast<double>(ms_inv),d_rstoich(j,k));  // KK_DOUBLE: d_prob is double
        }
      }

      sum_prob = static_cast<KK_FLOAT>(static_cast<double>(sum_prob) + SRA_KK_PROB(i));  // KK_DOUBLE: d_prob is double
    }

    if (sum_prob > static_cast<KK_FLOAT>(1.0)) correction = static_cast<KK_FLOAT>(1.0)/sum_prob;
    else scatter_prob = static_cast<KK_FLOAT>(1.0) - sum_prob;

    KK_FLOAT react_prob = scatter_prob;
    KK_FLOAT random_prob = static_cast<KK_FLOAT>(rand_gen.drand());

    if (react_prob > random_prob) {
      rand_pool.free_state(rand_gen);
      SRA_KK_PROB_RELEASE();
      return 0;
    }

    for (int i = 0; i < n; i++) {
      int j = d_list(ip->ispecies,i);
      react_prob = static_cast<KK_FLOAT>(static_cast<double>(react_prob) +  // KK_DOUBLE: cumulative probability
        SRA_KK_PROB(i) * static_cast<double>(correction));  // KK_DOUBLE: cumulative probability
      if (react_prob <= random_prob) continue;

      // reaction j fires

      if (ATOMIC_REDUCTION == 0) {
        d_nsingle()++;
        d_tally_single(j)++;
      } else {
        Kokkos::atomic_inc(&d_nsingle());
        Kokkos::atomic_inc(&d_tally_single(j));
      }

      // SURF mode: mark this surf element for the periodic state collate

      if (mode == SRA_KK::SURF) d_mark(idx) = 1;

      // update perspecies deltas for participating surf reactants/products

      auto a_species_delta = d_species_delta;
      for (int k = 0; k < d_nreactant(j); k++)
        if (d_rpart(j,k) == 1 && d_rstate(j,k) == 's')
          Kokkos::atomic_add(&a_species_delta(idx,d_rad(j,k)),-d_rstoich(j,k));
      for (int k = 0; k < d_nproduct(j); k++)
        if (d_ppart(j,k) == 1 && d_pstate(j,k) == 's')
          Kokkos::atomic_add(&a_species_delta(idx,d_pad(j,k)),d_pstoich(j,k));

      // post-reaction particle handling, mirrors SurfReactAdsorb::react()
      // cmodel post-reaction scatter supports every model the host
      //   readfile_gs() accepts; see scatter_cmodel()

      switch (d_type(j)) {

      case SRA_KK::DISSOCIATION:
        {
          KK_POS_FLOAT x[3]; KK_FLOAT v[3];
          ip->ispecies = d_products(j,0);
          int id = MAXSMALLINT*rand_gen.drand();
          memcpy(x,ip->x,3*sizeof(KK_POS_FLOAT));
          memcpy(v,ip->v,3*sizeof(KK_FLOAT));
          int jp_species;
          if (d_pstoich(j,0) == 2) jp_species = d_products(j,0);
          else jp_species = d_products(j,1);

          int index;
          if (ATOMIC_REDUCTION == 0) { index = d_nlocal(); d_nlocal()++; }
          else index = Kokkos::atomic_fetch_add(&d_nlocal(),1);

          int reallocflag = ParticleKokkos::add_particle_kokkos(d_particles,index,
                              id,jp_species,ip->icell,x,v,0.0,0.0);
          if (reallocflag) {
            d_retry() = 1;
            rand_pool.free_state(rand_gen);
            SRA_KK_PROB_RELEASE();
            return 0;
          }
          jp = &d_particles[index];
          rand_pool.free_state(rand_gen);
          SRA_KK_PROB_RELEASE();
          return (j + 1);
        }

      case SRA_KK::EXCHANGE:
        ip->ispecies = d_products(j,0);
        rand_pool.free_state(rand_gen);
        SRA_KK_PROB_RELEASE();
        return (j + 1);

      case SRA_KK::RECOMBINATION:
      case SRA_KK::AA:
      case SRA_KK::LH3:
      case SRA_KK::CD:
        ip = NULL;
        rand_pool.free_state(rand_gen);
        SRA_KK_PROB_RELEASE();
        return (j + 1);

      case SRA_KK::DA:
        {
          if (d_nprod_g(j) == 0) ip = NULL;
          else {
            int nn = 1;
            for (int pj = 1; pj < d_nproduct(j); pj++) {
              if (d_pstate(j,pj) == 'g') {
                if (nn == 1) {
                  nn++;
                  ip->ispecies = d_products(j,pj);
                  scatter_cmodel(ip,norm,d_cmodel_ip(j),j,0,rand_gen);
                  if (d_pstoich(j,pj) == 2) {
                    jp = create_particle(ip,d_products(j,pj),rand_gen,d_nlocal,d_retry);
                    if (!jp) {
                      rand_pool.free_state(rand_gen);
                      SRA_KK_PROB_RELEASE();
                      return 0;
                    }
                    scatter_cmodel(jp,norm,d_cmodel_ip(j),j,0,rand_gen);
                  }
                } else {
                  jp = create_particle(ip,d_products(j,pj),rand_gen,d_nlocal,d_retry);
                  if (!jp) {
                    rand_pool.free_state(rand_gen);
                    SRA_KK_PROB_RELEASE();
                    return 0;
                  }
                  scatter_cmodel(jp,norm,d_cmodel_jp(j),j,1,rand_gen);
                }
              }
            }
          }
          if (d_cmodel_ip(j) != SRA_KK::NOMODEL) velreset = 1;
          rand_pool.free_state(rand_gen);
          SRA_KK_PROB_RELEASE();
          return (j + 1);
        }

      case SRA_KK::LH1:
      case SRA_KK::ER:
        ip->ispecies = d_products(j,0);
        scatter_cmodel(ip,norm,d_cmodel_ip(j),j,0,rand_gen);
        if (d_cmodel_ip(j) != SRA_KK::NOMODEL) velreset = 1;
        rand_pool.free_state(rand_gen);
        SRA_KK_PROB_RELEASE();
        return (j + 1);

      case SRA_KK::CI:
        {
          ip->ispecies = d_products(j,0);
          scatter_cmodel(ip,norm,d_cmodel_ip(j),j,0,rand_gen);
          if (d_nprod_g_tot(j) == 2) {
            if (d_pstoich(j,0) == 2) {
              jp = create_particle(ip,d_products(j,0),rand_gen,d_nlocal,d_retry);
              if (!jp) {
                rand_pool.free_state(rand_gen);
                SRA_KK_PROB_RELEASE();
                return 0;
              }
              scatter_cmodel(jp,norm,d_cmodel_ip(j),j,0,rand_gen);
            } else {
              jp = create_particle(ip,d_products(j,1),rand_gen,d_nlocal,d_retry);
              if (!jp) {
                rand_pool.free_state(rand_gen);
                SRA_KK_PROB_RELEASE();
                return 0;
              }
              scatter_cmodel(jp,norm,d_cmodel_jp(j),j,1,rand_gen);
            }
          }
          if (d_cmodel_ip(j) != SRA_KK::NOMODEL) velreset = 1;
          rand_pool.free_state(rand_gen);
          SRA_KK_PROB_RELEASE();
          return (j + 1);
        }
      }
    }

    rand_pool.free_state(rand_gen);
    SRA_KK_PROB_RELEASE();
    return 0;
  }

  /* ----------------------------------------------------------------------
     apply a post-reaction collision model (cmodel) scatter to particle p
     SPECULAR mirrors SurfCollideSpecular::wrapper() (reflect, no RNG)
     NOMODEL is a no-op; every other model is replicated below
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void scatter_cmodel(OnePartKK *p, const KK_POS_FLOAT *norm, int cmodel,
                      int j, int useJp, rand_type &adsorb_rand) const
  {
    if (cmodel == SRA_KK::NOMODEL) return;
    if (cmodel == SRA_KK::SPECULAR) {       // SurfCollideSpecular::wrapper
      const int noslip_flag = useJp ? d_cmjp_flags(j,0) : d_cmip_flags(j,0);
      if (noslip_flag) MathExtraKokkos::negate3(p->v);
      else MathExtraKokkos::reflect3(p->v,norm);
      return;
    }

    // RNG: bit-exact uses the cmodel's own RanKnuth (EXACT serial); on GPU
    //   builds fall back to the surf-react RNG (not bit-exact, not gated here)

#ifdef SPARTA_KOKKOS_EXACT
    rand_type rg = d_cmodel_rand[cmodel];
#else
    rand_type &rg = adsorb_rand;
#endif

    // gather this reaction's cmodel coeffs/flags (ip or jp slot)

    KK_FLOAT cf[SRA_KK_MAXCMCOEFF];
    int fl[SRA_KK_MAXCMFLAG];
    for (int k = 0; k < SRA_KK_MAXCMCOEFF; k++)
      cf[k] = useJp ? d_cmjp_coeffs(j,k) : d_cmip_coeffs(j,k);
    for (int k = 0; k < SRA_KK_MAXCMFLAG; k++)
      fl[k] = useJp ? d_cmjp_flags(j,k) : d_cmip_flags(j,k);

    if (cmodel == SRA_KK::ADIABATIC) {
      adiabatic_scatter(p,norm,rg);                      // no coeffs
    } else if (cmodel == SRA_KK::IMPULSIVE) {
      const KK_FLOAT twall = cf[0];
      const int softsphere_flag = fl[0], step_flag = fl[1];
      const int double_flag = fl[2], intenergy_flag = fl[3];
      KK_FLOAT eng_ratio = 0.0, eff_mass = 0.0, u0_a = 0.0, u0_b = 0.0;
      if (softsphere_flag) { eng_ratio = cf[1]; eff_mass = cf[2]; }
      else { u0_a = cf[1]; u0_b = cf[2]; }
      const KK_FLOAT var_alpha = cf[3], theta_peak = cf[4];
      const KK_FLOAT cos_theta_pow = cf[5], cos_phi_pow = cf[6];
      int m = 7;
      KK_FLOAT step_size = 0.0, cos_theta_pow_2 = 0.0;
      KK_FLOAT rot_frac = 0.0, vib_frac = 0.0;
      if (step_flag) step_size = cf[m++];
      if (double_flag) cos_theta_pow_2 = cf[m++];
      if (intenergy_flag) { rot_frac = cf[m++]; vib_frac = cf[m++]; }
      impulsive_scatter(p,norm,twall,softsphere_flag,eng_ratio,eff_mass,
                        u0_a,u0_b,var_alpha,theta_peak,cos_theta_pow,
                        cos_phi_pow,step_flag,step_size,double_flag,
                        cos_theta_pow_2,intenergy_flag,rot_frac,vib_frac,rg);
    } else if (cmodel == SRA_KK::DIFFUSE) {
      diffuse_scatter(p,norm,cf[0],cf[1],rg);            // tsurf, acc
    } else if (cmodel == SRA_KK::CLL) {
      cll_scatter(p,norm,cf[0],cf[1],cf[2],cf[3],cf[4],fl[0],cf[5],rg);
    } else if (cmodel == SRA_KK::TD) {
      KK_FLOAT tsurf = cf[0];
      int barrier_flag = fl[0], initen_flag = fl[1], bond_flag = fl[2];
      int m = 1;
      KK_FLOAT barrier_val = 0.0;
      KK_FLOAT initen_trans = 0.0,initen_rot = 0.0,initen_vib = 0.0;
      KK_FLOAT bond_trans = 0.0,bond_rot = 0.0,bond_vib = 0.0;
      if (barrier_flag) barrier_val = cf[m++];
      if (initen_flag) { initen_trans = cf[m++]; initen_rot = cf[m++]; initen_vib = cf[m++]; }
      if (bond_flag) { bond_trans = cf[m++]; bond_rot = cf[m++]; bond_vib = cf[m++]; }
      td_scatter(p,norm,tsurf,barrier_flag,barrier_val,initen_flag,initen_trans,
                 initen_rot,initen_vib,bond_flag,bond_trans,bond_rot,bond_vib,rg);
    }
  }

  /* ----------------------------------------------------------------------
     replicas of the Kokkos surf-collide scatter device functions, drawing
     from the cmodel's RNG so they match the host wrapper bit-for-bit;
     cmodels never translate/rotate (trflag off)
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT erot_kk(int isp, KK_FLOAT temp, rand_type &rg) const
  {
    KK_FLOAT eng,a,erm,b;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz_);
    if (rotstyle_ == SRA_KK::NONE) return 0.0;
    if (d_species[isp].rotdof < 2) return 0.0;
    if (rotstyle_ == SRA_KK::DISCRETE && d_species[isp].rotdof == 2) {
      int irot = -Kokkos::log(drand_open(rg)) * static_cast<double>(temp) /  // KK_DOUBLE: truncated to an integer level
        static_cast<double>(d_species[isp].rottemp[0]);  // KK_DOUBLE: truncated to an integer level
      eng = irot * boltz_kk * d_species[isp].rottemp[0];
    } else if (rotstyle_ == SRA_KK::SMOOTH && d_species[isp].rotdof == 2) {
      eng = -Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))) * boltz_kk * temp;
    } else {
      a = static_cast<KK_FLOAT>(0.5)*d_species[isp].rotdof - static_cast<KK_FLOAT>(1.0);
      // candidate range must cover the tail of x^a*exp(-x) (mode a, mean a+1,
      // std dev sqrt(a+1)); scale the cut-off with dof rather than fixing it
      // at 10 kT, which is below the mean for large dof
      KK_FLOAT xmax = a + static_cast<KK_FLOAT>(1.0) + static_cast<KK_FLOAT>(9.0)*Kokkos::sqrt(a+static_cast<KK_FLOAT>(1.0));
      while (1) {
        erm = xmax*static_cast<KK_FLOAT>(rg.drand());
        b = Kokkos::pow(erm/a,a) * Kokkos::exp(a-erm);
        if (b > static_cast<KK_FLOAT>(rg.drand())) break;
      }
      eng = erm * boltz_kk * temp;
    }
    return eng;
  }

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT evib_kk(int isp, KK_FLOAT temp, rand_type &rg) const
  {
    KK_FLOAT eng,a,erm,b;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz_);
    if (vibstyle_ == SRA_KK::NONE || d_species[isp].vibdof < 2) return 0.0;
    eng = 0.0;
    if (vibstyle_ == SRA_KK::DISCRETE && d_species[isp].vibdof == 2) {
      int ivib = -Kokkos::log(drand_open(rg)) * static_cast<double>(temp) /  // KK_DOUBLE: truncated to an integer level
        static_cast<double>(d_species[isp].vibtemp[0]);  // KK_DOUBLE: truncated to an integer level
      eng = ivib * boltz_kk * d_species[isp].vibtemp[0];
    } else if (vibstyle_ == SRA_KK::SMOOTH || d_species[isp].vibdof >= 2) {
      if (d_species[isp].vibdof == 2)
        eng = -Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))) * boltz_kk * temp;
      else if (d_species[isp].vibdof > 2) {
        a = static_cast<KK_FLOAT>(0.5)*d_species[isp].vibdof - static_cast<KK_FLOAT>(1.0);
        // candidate range must cover the tail of x^a*exp(-x) (mode a, mean a+1,
        // std dev sqrt(a+1)); scale the cut-off with dof rather than fixing it
        // at 10 kT, which is below the mean for large dof
        KK_FLOAT xmax = a + static_cast<KK_FLOAT>(1.0) + static_cast<KK_FLOAT>(9.0)*Kokkos::sqrt(a+static_cast<KK_FLOAT>(1.0));
        while (1) {
          erm = xmax*static_cast<KK_FLOAT>(rg.drand());
          b = Kokkos::pow(erm/a,a) * Kokkos::exp(a-erm);
          if (b > static_cast<KK_FLOAT>(rg.drand())) break;
        }
        eng = erm * boltz_kk * temp;
      }
    }
    return eng;
  }


  /* ----------------------------------------------------------------------
     SurfCollideAdiabatic::scatter_isotropic() -- isotropic reflection at the
       incident speed; erot/evib are unchanged.  no coeffs, no flags
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void adiabatic_scatter(OnePartKK *p, const KK_POS_FLOAT *norm,
                         rand_type &rg) const
  {
    KK_FLOAT *v = p->v;
    const KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));

    KK_FLOAT tangent1[3],tangent2[3];
    tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
    tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
    tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);

    if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
      tangent2[0] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[1] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[2] = static_cast<KK_FLOAT>(rg.drand());
      MathExtraKokkos::cross3(norm,tangent2,tangent1);
    }

    MathExtraKokkos::norm3(tangent1);
    MathExtraKokkos::cross3(norm,tangent1,tangent2);

    const KK_FLOAT vmag = MathExtraKokkos::len3(v);
    const KK_FLOAT theta = static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rg.drand());
    const KK_FLOAT f_phi = static_cast<KK_FLOAT>(rg.drand());
    const KK_FLOAT sqrt_f_phi = Kokkos::sqrt(f_phi);

    const KK_FLOAT vperp = vmag * Kokkos::sqrt(static_cast<KK_FLOAT>(1.0) - f_phi);
    const KK_FLOAT vtan1 = vmag * sqrt_f_phi * Kokkos::sin(theta);
    const KK_FLOAT vtan2 = vmag * sqrt_f_phi * Kokkos::cos(theta);

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];
  }

  /* ----------------------------------------------------------------------
     SurfCollideImpulsive::impulsive(), with the style's member state passed
       in from this reaction's flattened cmodel coeffs/flags
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  void impulsive_scatter(OnePartKK *p, const KK_POS_FLOAT *norm,
                         const KK_FLOAT twall,
                         const int softsphere_flag, const KK_FLOAT eng_ratio,
                         const KK_FLOAT eff_mass, const KK_FLOAT u0_a,
                         const KK_FLOAT u0_b, const KK_FLOAT var_alpha,
                         const KK_FLOAT theta_peak, const KK_FLOAT cos_theta_pow,
                         const KK_FLOAT cos_phi_pow,
                         const int step_flag, const KK_FLOAT step_size,
                         const int double_flag, const KK_FLOAT cos_theta_pow_2,
                         const int intenergy_flag, const KK_FLOAT rot_frac,
                         const KK_FLOAT vib_frac, rand_type &rg) const
  {
    const KK_FLOAT var_alpha_sq = var_alpha*var_alpha;
    const int ispecies = p->ispecies;
    const KK_FLOAT mass = static_cast<KK_FLOAT>(d_species[ispecies].mass);

    KK_FLOAT *v = p->v;
    const KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));

    KK_FLOAT tangent1[3],tangent2[3];
    tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
    tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
    tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);

    if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
      tangent2[0] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[1] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[2] = static_cast<KK_FLOAT>(rg.drand());
      MathExtraKokkos::cross3(norm,tangent2,tangent1);
    }

    MathExtraKokkos::norm3(tangent1);
    MathExtraKokkos::cross3(norm,tangent1,tangent2);

    const KK_FLOAT tan1 = MathExtraKokkos::dot3(v,tangent1);
    const KK_FLOAT tan2 = MathExtraKokkos::dot3(v,tangent2);

    const KK_FLOAT v_i_mag_sq = MathExtraKokkos::lensq3(v);
    const KK_FLOAT E_i = static_cast<KK_FLOAT>(0.5) * mass * v_i_mag_sq;
    const KK_FLOAT theta_i = Kokkos::acos(-dot/Kokkos::sqrt(v_i_mag_sq));
    const KK_FLOAT phi_i = Kokkos::atan2(tan2,tan1);
    const KK_FLOAT phi_peak = static_cast<KK_FLOAT>(MathConst::MY_2PI) - phi_i;

    KK_FLOAT theta_f = 0.0, phi_f = 0.0;
    KK_FLOAT P = 0.0;

    while (static_cast<KK_FLOAT>(drand_open(rg)) > P) {
      theta_f = static_cast<KK_FLOAT>(MathConst::MY_PI2) * static_cast<KK_FLOAT>(rg.drand());
      P = Kokkos::pow(Kokkos::cos( theta_f - theta_peak ),cos_theta_pow) * Kokkos::sin(theta_f);
      if (double_flag) {
        if (theta_f > theta_peak)
          P = Kokkos::pow(Kokkos::cos( theta_f - theta_peak ),cos_theta_pow_2) * Kokkos::sin(theta_f);
      }
      if (step_flag) {
        KK_FLOAT func_step = 0.0;
        const KK_FLOAT tan_theta = Kokkos::tan(theta_f);
        const KK_FLOAT cotangent = static_cast<KK_FLOAT>(1.0)/tan_theta;
        if (cotangent > step_size) func_step = 1 - step_size*tan_theta;
        P *= func_step;
      }
    }

    P = 0.0;
    while (static_cast<KK_FLOAT>(drand_open(rg)) > P) {
      phi_f = phi_peak + static_cast<KK_FLOAT>(MathConst::MY_PI) * (2*static_cast<KK_FLOAT>(rg.drand()) - 1);
      P = Kokkos::pow(Kokkos::cos( static_cast<KK_FLOAT>(0.5)*(phi_f - phi_peak) ),cos_phi_pow);
    }

    if (phi_f > static_cast<KK_FLOAT>(MathConst::MY_PI)) phi_f -= static_cast<KK_FLOAT>(MathConst::MY_2PI);
    else if (phi_f < -static_cast<KK_FLOAT>(MathConst::MY_PI)) phi_f += static_cast<KK_FLOAT>(MathConst::MY_2PI);

    KK_FLOAT v_f_avg = 0.0;
    if (softsphere_flag) {
      const KK_FLOAT mu =
        static_cast<KK_FLOAT>(d_species[ispecies].molwt/static_cast<double>(eff_mass));  // KK_DOUBLE: molwt is double
      const KK_FLOAT cos_khi = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_PI) - theta_i - theta_f);
      const KK_FLOAT sin_khi_sq = 1 - cos_khi*cos_khi;
      const KK_FLOAT dE = 2*mu/((mu+1)*(mu+1)) *
        (1 + mu*sin_khi_sq + eng_ratio*(mu+1)/(2*mu) -
         cos_khi*Kokkos::sqrt(1 - mu*mu*sin_khi_sq - eng_ratio*(mu + 1)));
      const KK_FLOAT E_f_avg = E_i * (1 - dE);
      v_f_avg = var_alpha_sq * Kokkos::sqrt(mass/(2*E_f_avg)) *
        (2*E_f_avg/(mass*var_alpha_sq) - 1);
    } else {
      v_f_avg = u0_a*twall + u0_b;
    }

    const KK_FLOAT v_f_max = static_cast<KK_FLOAT>(0.5) * (v_f_avg + Kokkos::sqrt(v_f_avg*v_f_avg + 6*var_alpha_sq));
    const KK_FLOAT f_max = v_f_max*v_f_max*v_f_max *
      Kokkos::exp(-(v_f_max - v_f_avg) * (v_f_max - v_f_avg)/(var_alpha_sq));

    KK_FLOAT v_f_mag = 0.0;
    P = 0.0;
    while (static_cast<KK_FLOAT>(drand_open(rg)) > P) {
      v_f_mag = v_f_max + 3 * var_alpha * ( 2 * static_cast<KK_FLOAT>(rg.drand()) - 1 );
      P = v_f_mag*v_f_mag*v_f_mag/(f_max) *
        Kokkos::exp(-(v_f_mag - v_f_avg)*(v_f_mag - v_f_avg)/(var_alpha_sq));
    }

    const KK_FLOAT vperp = v_f_mag * Kokkos::cos(theta_f);
    const KK_FLOAT vtan1 = v_f_mag * Kokkos::sin(theta_f) * Kokkos::cos(phi_f);
    const KK_FLOAT vtan2 = v_f_mag * Kokkos::sin(theta_f) * Kokkos::sin(phi_f);

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];

    if (intenergy_flag) {
      const KK_FLOAT E_f = static_cast<KK_FLOAT>(0.5) * mass * v_f_mag * v_f_mag;
      const KK_FLOAT extra_energy = E_i - E_f;

      if (rotstyle_ == SRA_KK::NONE || d_species[ispecies].rotdof < 2) p->erot = 0.0;
      else p->erot += rot_frac*extra_energy;

      const int vibdof = d_species[ispecies].vibdof;
      if (vibstyle_ == SRA_KK::NONE || vibdof < 2) {
        p->evib = 0.0;
      } else {
        const KK_FLOAT *vibtemp = d_species[ispecies].vibtemp;
        const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz_);
        const KK_FLOAT evib_val = p->evib + vib_frac*extra_energy;
        if (vibstyle_ == SRA_KK::SMOOTH) {
          p->evib = evib_val;
        } else if (vibdof == 2) {
          const int ivib = static_cast<double>(evib_val) /  // KK_DOUBLE: truncated to an integer level
            (boltz_*static_cast<double>(vibtemp[0]));  // KK_DOUBLE: truncated to an integer level
          p->evib = ivib * boltz_kk * vibtemp[0];
        } else {
          const int nvibmode = d_species[ispecies].nvibmode;
          KK_FLOAT tot_temp = 0.0, evib_sum = 0.0;
          for (int imode = 0; imode < nvibmode; imode++)
            tot_temp += vibtemp[imode];
          for (int imode = 0; imode < nvibmode; imode++) {
            const int ivib = static_cast<double>(evib_val) /  // KK_DOUBLE: truncated to an integer level
              (boltz_*static_cast<double>(tot_temp));  // KK_DOUBLE: truncated to an integer level
            evib_sum += ivib * boltz_kk * vibtemp[imode];
          }
          p->evib = evib_sum;
        }
      }
    }
  }

  KOKKOS_INLINE_FUNCTION
  void diffuse_scatter(OnePartKK *p, const KK_POS_FLOAT *norm,
                       KK_FLOAT twall, KK_FLOAT acc, rand_type &rg) const
  {
    if (static_cast<KK_FLOAT>(rg.drand()) > acc) {
      MathExtraKokkos::reflect3(p->v,norm);
    } else {
      KK_FLOAT tangent1[3],tangent2[3];
      int isp = p->ispecies;
      KK_FLOAT vrm = static_cast<KK_FLOAT>(Kokkos::sqrt(static_cast<double>(2.0)*boltz_*  // KK_DOUBLE: mass is double
        static_cast<double>(twall) / d_species[isp].mass));  // KK_DOUBLE: mass is double
      KK_FLOAT vperp = vrm * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
      KK_FLOAT theta = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rg.drand());
      KK_FLOAT vtangent = vrm * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
      KK_FLOAT vtan1 = vtangent * Kokkos::sin(theta);
      KK_FLOAT vtan2 = vtangent * Kokkos::cos(theta);
      KK_FLOAT *v = p->v;
      KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));
      tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
      tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
      tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);
      if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
        tangent2[0] = static_cast<KK_FLOAT>(rg.drand());
        tangent2[1] = static_cast<KK_FLOAT>(rg.drand());
        tangent2[2] = static_cast<KK_FLOAT>(rg.drand());
        MathExtraKokkos::cross3(norm,tangent2,tangent1);
      }
      MathExtraKokkos::norm3(tangent1);
      MathExtraKokkos::cross3(norm,tangent1,tangent2);
      v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
      v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
      v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];
      p->erot = erot_kk(isp,twall,rg);
      p->evib = evib_kk(isp,twall,rg);
    }
  }

  KOKKOS_INLINE_FUNCTION
  void cll_scatter(OnePartKK *p, const KK_POS_FLOAT *norm, KK_FLOAT twall,
                   KK_FLOAT acc_n, KK_FLOAT acc_t, KK_FLOAT acc_rot, KK_FLOAT acc_vib,
                   int pflag, KK_FLOAT eccen, rand_type &rg) const
  {
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz_);
    KK_FLOAT tangent1[3],tangent2[3];
    int ispecies = p->ispecies;
    KK_FLOAT *v = p->v;
    KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));
    KK_FLOAT vrm,vperp,vtan1,vtan2;

    tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
    tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
    tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);
    if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
      tangent2[0] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[1] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[2] = static_cast<KK_FLOAT>(rg.drand());
      MathExtraKokkos::cross3(norm,tangent2,tangent1);
    }
    MathExtraKokkos::norm3(tangent1);
    MathExtraKokkos::cross3(norm,tangent1,tangent2);
    KK_FLOAT tan1 = MathExtraKokkos::dot3(v,tangent1);

    vrm = static_cast<KK_FLOAT>(Kokkos::sqrt(static_cast<double>(2.0)*boltz_ *  // KK_DOUBLE: mass is double
      static_cast<double>(twall) / d_species[ispecies].mass));  // KK_DOUBLE: mass is double

    KK_FLOAT r_1 = Kokkos::sqrt(-acc_n*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
    KK_FLOAT theta_1 = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rg.drand());
    KK_FLOAT dot_norm = dot/vrm * Kokkos::sqrt(1-acc_n);
    vperp = vrm * Kokkos::sqrt(r_1*r_1 + dot_norm*dot_norm + 2*r_1*dot_norm*Kokkos::cos(theta_1));

    KK_FLOAT r_2 = Kokkos::sqrt(-acc_t*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
    KK_FLOAT theta_2 = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rg.drand());
    KK_FLOAT vtangent = tan1/vrm * Kokkos::sqrt(1-acc_t);
    vtan1 = vrm * (vtangent + r_2*Kokkos::cos(theta_2));
    vtan2 = vrm * r_2 * Kokkos::sin(theta_2);

    if (pflag) {
      KK_FLOAT tan2 = MathExtraKokkos::dot3(v,tangent2);
      KK_FLOAT phi_i,psi_i,theta_f,phi_f,psi_f,cos_beta;
      psi_i = Kokkos::acos(dot*dot/MathExtraKokkos::lensq3(v));
      phi_i = Kokkos::atan2(tan2,tan1);
      KK_FLOAT v_mag = Kokkos::sqrt(vperp*vperp + vtan1*vtan1 + vtan2*vtan2);
      KK_FLOAT P = 0;
      while (static_cast<KK_FLOAT>(drand_open(rg)) > P) {
        phi_f = static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rg.drand());
        psi_f = static_cast<KK_FLOAT>(Kokkos::acos(static_cast<double>(1.0) -  // KK_DOUBLE: 1 - drand()
          static_cast<double>(rg.drand())));  // KK_DOUBLE: 1 - drand() can round to 0 in float
        cos_beta = Kokkos::cos(psi_i)*Kokkos::cos(psi_f) + Kokkos::sin(psi_i)*Kokkos::sin(psi_f)*Kokkos::cos(phi_i - phi_f);
        P = (1-eccen)/(1-eccen*cos_beta);
      }
      theta_f = Kokkos::acos(Kokkos::sqrt(Kokkos::cos(psi_f)));
      vperp = v_mag * Kokkos::cos(theta_f);
      vtan1 = v_mag * Kokkos::sin(theta_f) * Kokkos::cos(phi_f);
      vtan2 = v_mag * Kokkos::sin(theta_f) * Kokkos::sin(phi_f);
    }

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];

    // rotational component (CLL partial accommodation)

    if (rotstyle_ == SRA_KK::NONE || d_species[ispecies].rotdof < 2) p->erot = 0.0;
    else {
      KK_FLOAT erot_mag = Kokkos::sqrt(p->erot*(1-acc_rot)/(boltz_kk*twall));
      KK_FLOAT r_rot,cos_theta_rot,A_rot,X_rot;
      if (d_species[ispecies].rotdof == 2) {
        r_rot = Kokkos::sqrt(-acc_rot*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
        cos_theta_rot = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rg.drand()));
      } else {
        A_rot = 0;
        while (A_rot < static_cast<KK_FLOAT>(rg.drand())) {
          X_rot = 4*static_cast<KK_FLOAT>(rg.drand());
          A_rot = static_cast<KK_FLOAT>(2.71828182845904523536028747)*X_rot*X_rot*Kokkos::exp(-X_rot*X_rot);
        }
        r_rot = Kokkos::sqrt(acc_rot)*X_rot;
        cos_theta_rot = 2*static_cast<KK_FLOAT>(rg.drand()) - 1;
      }
      p->erot = boltz_kk * twall *
        (r_rot*r_rot + erot_mag*erot_mag + 2*r_rot*erot_mag*cos_theta_rot);
    }

    // vibrational component

    int vibdof = d_species[ispecies].vibdof;
    KK_FLOAT r_vib,cos_theta_vib,A_vib,X_vib,evib_mag,evib_val;
    if (vibstyle_ == SRA_KK::NONE || vibdof < 2) p->evib = 0.0;
    else if (vibstyle_ == SRA_KK::DISCRETE && vibdof == 2) {
      // evib_star = random energy within the incident vibrational level,
      //   Boltzmann distributed at twall over [0,k*vibtemp), as in
      //   SurfCollideCLL::cll()

      KK_FLOAT evib_star = static_cast<KK_FLOAT>(
        -Kokkos::log(static_cast<double>(1.0) - static_cast<double>(rg.drand()) *  // KK_DOUBLE: 1 - drand()
             (static_cast<double>(1.0) -  // KK_DOUBLE: 1 - drand() can round in float
              static_cast<double>(Kokkos::exp(-d_species[ispecies].vibtemp[0]/twall)))) *  // KK_DOUBLE: 1 - drand()
        boltz_ * static_cast<double>(twall));  // KK_DOUBLE: 1 - drand() can round in float
      evib_val = p->evib + evib_star;
      evib_mag = Kokkos::sqrt(evib_val*(1-acc_vib)/(boltz_kk*twall));
      r_vib = Kokkos::sqrt(-acc_vib*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
      cos_theta_vib = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rg.drand()));
      evib_val = boltz_kk * twall *
        (r_vib*r_vib + evib_mag*evib_mag + 2*r_vib*evib_mag*cos_theta_vib);
      int ivib = static_cast<double>(evib_val) /  // KK_DOUBLE: truncated to an integer level
        (boltz_*static_cast<double>(d_species[ispecies].vibtemp[0]));  // KK_DOUBLE: truncated to an integer level
      p->evib = ivib * boltz_kk * d_species[ispecies].vibtemp[0];
    }
    else if (vibstyle_ == SRA_KK::SMOOTH || vibdof >= 2) {
      evib_mag = Kokkos::sqrt(p->evib*(1-acc_vib)/(boltz_kk*twall));
      if (vibdof == 2) {
        r_vib = Kokkos::sqrt(-acc_vib*Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
        cos_theta_vib = Kokkos::cos(static_cast<KK_FLOAT>(MathConst::MY_2PI)*static_cast<KK_FLOAT>(rg.drand()));
      } else {
        A_vib = 0;
        while (A_vib < static_cast<KK_FLOAT>(rg.drand())) {
          X_vib = 4*static_cast<KK_FLOAT>(rg.drand());
          A_vib = static_cast<KK_FLOAT>(2.71828182845904523536028747)*X_vib*X_vib*Kokkos::exp(-X_vib*X_vib);
        }
        r_vib = Kokkos::sqrt(acc_vib)*X_vib;
        cos_theta_vib = 2*static_cast<KK_FLOAT>(rg.drand()) - 1;
      }
      p->evib = boltz_kk * twall *
        (r_vib*r_vib + evib_mag*evib_mag + 2*r_vib*evib_mag*cos_theta_vib);
    }
  }

  KOKKOS_INLINE_FUNCTION
  void td_scatter(OnePartKK *p, const KK_POS_FLOAT *norm, KK_FLOAT twall,
                  int barrier_flag, KK_FLOAT barrier_val,
                  int initen_flag, KK_FLOAT initen_trans, KK_FLOAT initen_rot, KK_FLOAT initen_vib,
                  int bond_flag, KK_FLOAT bond_trans, KK_FLOAT bond_rot, KK_FLOAT bond_vib,
                  rand_type &rg) const
  {
    KK_FLOAT tangent1[3],tangent2[3];
    int ispecies = p->ispecies;
    const KK_FLOAT boltz_kk = static_cast<KK_FLOAT>(boltz_);
    KK_FLOAT *v = p->v;
    KK_FLOAT dot = static_cast<KK_FLOAT>(MathExtraKokkos::dot3(v,norm));

    tangent1[0] = v[0] - dot*static_cast<KK_FLOAT>(norm[0]);
    tangent1[1] = v[1] - dot*static_cast<KK_FLOAT>(norm[1]);
    tangent1[2] = v[2] - dot*static_cast<KK_FLOAT>(norm[2]);
    if (MathExtraKokkos::lensq3(tangent1) == static_cast<KK_FLOAT>(0.0)) {
      tangent2[0] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[1] = static_cast<KK_FLOAT>(rg.drand());
      tangent2[2] = static_cast<KK_FLOAT>(rg.drand());
      MathExtraKokkos::cross3(norm,tangent2,tangent1);
    }
    MathExtraKokkos::norm3(tangent1);
    MathExtraKokkos::cross3(norm,tangent1,tangent2);

    KK_FLOAT mass = static_cast<KK_FLOAT>(d_species[ispecies].mass);
    KK_FLOAT E_i = static_cast<KK_FLOAT>(0.5) * mass * MathExtraKokkos::lensq3(v);
    KK_FLOAT E_t = boltz_kk * twall;
    if (bond_flag) E_t += boltz_kk*bond_trans;
    if (initen_flag) E_t += E_i*initen_trans;
    KK_FLOAT E_n = E_t;
    if (barrier_flag) E_n += boltz_kk*barrier_val;

    KK_FLOAT vrm_n = Kokkos::sqrt(static_cast<KK_FLOAT>(2.0)*E_n / mass);
    KK_FLOAT vrm_t = Kokkos::sqrt(static_cast<KK_FLOAT>(2.0)*E_t / mass);
    KK_FLOAT vperp = vrm_n * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
    KK_FLOAT theta = static_cast<KK_FLOAT>(MathConst::MY_2PI) * static_cast<KK_FLOAT>(rg.drand());
    KK_FLOAT vtangent = vrm_t * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rg))));
    KK_FLOAT vtan1 = vtangent * Kokkos::sin(theta);
    KK_FLOAT vtan2 = vtangent * Kokkos::cos(theta);

    v[0] = vperp*static_cast<KK_FLOAT>(norm[0]) + vtan1*tangent1[0] + vtan2*tangent2[0];
    v[1] = vperp*static_cast<KK_FLOAT>(norm[1]) + vtan1*tangent1[1] + vtan2*tangent2[1];
    v[2] = vperp*static_cast<KK_FLOAT>(norm[2]) + vtan1*tangent1[2] + vtan2*tangent2[2];

    KK_FLOAT twall_rot = twall, twall_vib = twall;
    if (bond_flag) { twall_rot += bond_rot; twall_vib += bond_vib; }
    if (initen_flag) { twall_rot += E_i*initen_rot/boltz_kk; twall_vib += E_i*initen_vib/boltz_kk; }

    p->erot = erot_kk(ispecies,twall_rot,rg);
    p->evib = evib_kk(ispecies,twall_vib,rg);
  }

  /* ----------------------------------------------------------------------
     create a new particle (copy of ip's x,v) of species sp, mirrors the
     add_particle path in SurfReactAdsorb::react(); returns ptr or NULL on
     realloc (caller retries the whole move)
  ------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  OnePartKK *create_particle(OnePartKK *ip, int sp,
                                     rand_type &rand_gen,
                                     const DAT::t_int_scalar &d_nlocal,
                                     const DAT::t_int_scalar &d_retry) const
  {
    KK_POS_FLOAT x[3]; KK_FLOAT v[3];
    memcpy(x,ip->x,3*sizeof(KK_POS_FLOAT));
    memcpy(v,ip->v,3*sizeof(KK_FLOAT));
    int id = MAXSMALLINT*rand_gen.drand();

    int index = Kokkos::atomic_fetch_add(&d_nlocal(),1);
    int reallocflag = ParticleKokkos::add_particle_kokkos(d_particles,index,
                        id,sp,ip->icell,x,v,0.0,0.0);
    if (reallocflag) {
      d_retry() = 1;
      return NULL;
    }
    return &d_particles[index];
  }

  KOKKOS_INLINE_FUNCTION
  KK_FLOAT stoich_pow_kk(int base, int p) const
  {
    const KK_FLOAT THIRD = static_cast<KK_FLOAT>(1.0)/static_cast<KK_FLOAT>(3.0);
    switch (p) {
    case 0: return 1.0;
    case 1: return (base >= p) ? static_cast<KK_FLOAT>(base) : static_cast<KK_FLOAT>(0.0);
    case 2: return (base >= p) ? static_cast<KK_FLOAT>(0.5)*base*(base-1) : static_cast<KK_FLOAT>(0.0);
    case 3: return (base >= p) ? static_cast<KK_FLOAT>(0.5)*static_cast<KK_FLOAT>(THIRD)*base*(base-1)*(base-2) : static_cast<KK_FLOAT>(0.0);
    case 4: return (base >= p) ? static_cast<KK_FLOAT>(0.125)*static_cast<KK_FLOAT>(THIRD)*base*(base-1)*(base-2)*(base-3) : static_cast<KK_FLOAT>(0.0);
    case 5: return (base >= p) ? static_cast<KK_FLOAT>(0.025)*static_cast<KK_FLOAT>(THIRD)*base*(base-1)*(base-2)*(base-3)*(base-4) : static_cast<KK_FLOAT>(0.0);
    case 6: return (base >= p) ? static_cast<KK_FLOAT>(0.0125)*static_cast<KK_FLOAT>(THIRD)*static_cast<KK_FLOAT>(THIRD)*base*(base-1)*(base-2)*(base-3)*(base-4)*(base-5) : static_cast<KK_FLOAT>(0.0);
    }
    return 0.0;
  }
};

}

#endif
#endif
