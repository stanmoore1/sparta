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

#ifdef REACT_CLASS

ReactStyle(tce/qk/kk,ReactTCEQKKokkos)

#else

#ifndef SPARTA_REACT_TCE_QK_KOKKOS_H
#define SPARTA_REACT_TCE_QK_KOKKOS_H

#include "math.h"
#include "react_bird_kokkos.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

class ReactTCEQKKokkos : public ReactBirdKokkos {
 public:
  ReactTCEQKKokkos(class SPARTA *, int, char **);
  ReactTCEQKKokkos(class SPARTA* sparta) : ReactBirdKokkos(sparta) {copy = 1;}
  void init();
  int attempt(Particle::OnePart *, Particle::OnePart *,
              double, double, double, double &, int &) {return 0;}

  enum{DISSOCIATION,EXCHANGE,IONIZATION,RECOMBINATION};   // reaction types
  enum{ARRHENIUS,QUANTUM};                                // reaction styles

/* ----------------------------------------------------------------------
   TCE probability of ARRHENIUS reaction r for this collision, uncapped,
     0.0 if energetically impossible, mirrors ReactTCEQK::tce_prob()
   draws at most the one random number ushare of rotational_share_kk(),
     shared by all reactions of the collision, so a second evaluation
     gives the same value
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
double tce_prob_kk(const OneReactionKokkos *r, KK_FLOAT pre_etrans,  // KK_DOUBLE: TCE probability is computed in double
                   KK_FLOAT pre_erot, KK_FLOAT pre_ave_rotdof, KK_FLOAT &ushare,
                   rand_type &rand_gen) const
{
  KK_FLOAT ecc = pre_etrans;
  if (pre_ave_rotdof > static_cast<KK_FLOAT>(0.1))
    ecc += pre_erot*rotational_share_kk(static_cast<KK_FLOAT>(r->d_coeff[0]),pre_ave_rotdof,
                                        ushare,rand_gen);
  KK_FLOAT e_excess;
  if (r->d_coeff[1] > -r->d_coeff[4]) e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) - r->d_coeff[1]);  // KK_DOUBLE: reaction coefficients are double
  else e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double
  if (e_excess <= static_cast<KK_FLOAT>(0.0)) return 0.0;

  switch (r->type) {
  case DISSOCIATION:
  case EXCHANGE:
    {
      const double z = r->d_coeff[0];      // KK_DOUBLE: reaction coefficients are double
      const double eta = r->d_coeff[3];    // KK_DOUBLE: reaction coefficients are double
      const double omega = r->d_coeff[5];  // KK_DOUBLE: reaction coefficients are double
      return r->d_coeff[2] *
        Kokkos::tgamma(z+static_cast<double>(2.5)-omega) /  // KK_DOUBLE: TCE probability is computed in double
        MAX(static_cast<double>(1.0e-6),Kokkos::tgamma(z+eta+static_cast<double>(1.5))) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(ecc)-r->d_coeff[1],eta-static_cast<double>(1.0)+omega) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(1.0)-r->d_coeff[1]/static_cast<double>(ecc),  // KK_DOUBLE: TCE probability is computed in double
          z+static_cast<double>(1.5)-omega);  // KK_DOUBLE: TCE probability is computed in double
    }
  default:
    Kokkos::abort("ReactTCEQKKokkos: Unknown outcome in reaction\n");
    break;
  }
  return 0.0;
}

/* ----------------------------------------------------------------------
   top-level screen of energetically impossible reactions (total energy),
     mirrors ReactTCEQK::energetic()
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int energetic_kk(const OneReactionKokkos *r, KK_FLOAT pre_etotal) const
{
  if (r->d_coeff[1] > -r->d_coeff[4])
    return (static_cast<double>(pre_etotal) - r->d_coeff[1] > static_cast<double>(0.0));  // KK_DOUBLE: reaction coefficients are double
  return (static_cast<double>(pre_etotal) + r->d_coeff[4] > static_cast<double>(0.0));  // KK_DOUBLE: reaction coefficients are double
}

/* ----------------------------------------------------------------------
   hybrid TCE/QK reaction attempt, device version
   mirrors ReactTCEQK::attempt(): the ARRHENIUS reactions share one random
     number and a cumulative sum of their probabilities, each capped at 1,
     selected in proportion if the sum exceeds 1; each QUANTUM reaction is
     attempted in list order with its own random numbers
   a TCE probability < 0 or > 1 is flagged for the once-per-run host
     warning as in ReactTCEKokkos, the atomics run only for such a reaction
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
int attempt_kk(OnePartKK *ip, OnePartKK *jp,
         KK_FLOAT pre_etrans, KK_FLOAT pre_erot, KK_FLOAT pre_evib,
         KK_FLOAT &post_etotal, int &kspecies,
         int & /*recomb_species*/, double & /*recomb_density*/,  // KK_DOUBLE: recombination density
         const t_species_1d_const &d_species) const
{
  const int isp = ip->ispecies;
  const int jsp = jp->ispecies;

  const int n = d_reactions(isp,jsp).n;
  if (n == 0) return 0;
  auto& d_list = d_reactions(isp,jsp).d_list;

  const KK_FLOAT pre_ave_rotdof = (d_species[isp].rotdof + d_species[jsp].rotdof)/static_cast<KK_FLOAT>(2.0);
  const KK_FLOAT omega = d_omega(isp,jsp);
  const KK_FLOAT pre_etotal = pre_etrans + pre_erot + pre_evib;

  rand_type rand_gen = rand_pool.get_state();

  // single random number and capped cumulative probability of the TCE
  //   reactions; scale = max(1,total TCE probability), computed only once
  //   the cumulative sum first exceeds the random number, < 0 = unknown

  double tce_cum = 0.0;  // KK_DOUBLE: cumulative probability selects a reaction
  const double tce_random_prob = rand_gen.drand();  // KK_DOUBLE: selects a reaction, can round to 1 in float
  double scale = -1.0;  // KK_DOUBLE: cumulative probability selects a reaction
  KK_FLOAT ushare = -1.0;

  for (int i = 0; i < n; i++) {
    OneReactionKokkos *r = &d_rlist[d_list[i]];

    // top-level energetic-possibility screen (uses total energy)

    if (!energetic_kk(r,pre_etotal)) continue;

    int fired = 0;

    if (r->style == ARRHENIUS) {
      double p = tce_prob_kk(r,pre_etrans,pre_erot,pre_ave_rotdof,ushare,rand_gen);  // KK_DOUBLE: cumulative probability selects a reaction
      if (p < static_cast<double>(0.0)) Kokkos::atomic_or(&d_prob_warn(),1);  // KK_DOUBLE: cumulative probability selects a reaction
      int capped = 0;
      if (p > static_cast<double>(1.0)) {  // KK_DOUBLE: cumulative probability selects a reaction
        p = 1.0;
        capped = 1;
      }
      const double before = tce_cum;  // KK_DOUBLE: cumulative probability selects a reaction
      tce_cum += p;

      if (scale < static_cast<double>(0.0) && tce_cum > tce_random_prob) {  // KK_DOUBLE: cumulative probability selects a reaction
        double total = tce_cum;  // KK_DOUBLE: cumulative probability selects a reaction
        for (int j = i+1; j < n; j++) {
          const OneReactionKokkos *rj = &d_rlist[d_list[j]];
          if (rj->style != ARRHENIUS || !energetic_kk(rj,pre_etotal)) continue;
          double pj = tce_prob_kk(rj,pre_etrans,pre_erot,pre_ave_rotdof,  // KK_DOUBLE: cumulative probability selects a reaction
                                  ushare,rand_gen);
          if (pj > static_cast<double>(1.0)) pj = 1.0;  // KK_DOUBLE: cumulative probability selects a reaction
          total += pj;
        }
        scale = (total > static_cast<double>(1.0)) ? total : static_cast<double>(1.0);  // KK_DOUBLE: cumulative probability selects a reaction
        if (total > static_cast<double>(1.0)) {  // KK_DOUBLE: cumulative probability selects a reaction
          Kokkos::atomic_or(&d_prob_warn(),2);
          Kokkos::atomic_max(&d_prob_big(),nlist - d_list[i]);
        }
      }
      if (capped || (before <= static_cast<double>(1.0) && tce_cum > static_cast<double>(1.0))) {  // KK_DOUBLE: cumulative probability selects a reaction
        Kokkos::atomic_or(&d_prob_warn(),2);
        Kokkos::atomic_max(&d_prob_big(),nlist - d_list[i]);
      }

      if (scale > static_cast<double>(0.0) && tce_cum > tce_random_prob*scale) fired = 1;  // KK_DOUBLE: cumulative probability selects a reaction

    } else {

      // QK reactions draw their own random number

      const KK_FLOAT random_prob = static_cast<KK_FLOAT>(rand_gen.drand());

      KK_FLOAT react_prob = 0.0;
      KK_FLOAT ecc2 = pre_etrans;
      if (pre_ave_rotdof > static_cast<KK_FLOAT>(0.1)) ecc2 += pre_erot*static_cast<KK_FLOAT>(r->d_coeff[0])/pre_ave_rotdof;
      KK_FLOAT e_excess;
      if (r->d_coeff[1] > -r->d_coeff[4]) e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc2) - r->d_coeff[1]);  // KK_DOUBLE: reaction coefficients are double
      else e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc2) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double

      if (e_excess > static_cast<KK_FLOAT>(0.0)) {

        // QK model uses vibrational state of the molecule
        // use R1 (dissociating species) if it vibrates, else the other reactant
        // R1 may be either I or J since reaction list includes both orders
        // if neither vibrates, no reaction (mirrors ReactTCEQK::attempt_qk())

        OnePartKK *mp = ip;
        OnePartKK *op = jp;
        if (ip->ispecies != r->d_reactants[0]) {
          mp = jp;
          op = ip;
        }
        if (d_species[mp->ispecies].vibtemp[0] <= static_cast<KK_FLOAT>(0.0)) mp = op;
        const int msp = mp->ispecies;
        const KK_FLOAT inverse_kT = (d_species[msp].vibtemp[0] > static_cast<KK_FLOAT>(0.0)) ?
          static_cast<KK_FLOAT>(1.0) / (boltz * d_species[msp].vibtemp[0]) : static_cast<KK_FLOAT>(0.0);
        int iv = 0,ilevel,maxlev,limlev;
        KK_FLOAT eccq;
        if (d_species[msp].vibtemp[0] > static_cast<KK_FLOAT>(0.0)) {
          switch (r->type) {
          case DISSOCIATION:
            {
              eccq = pre_etrans + mp->evib;
              maxlev = static_cast<int> (eccq * inverse_kT);
              limlev = static_cast<int> (Kokkos::fabs(r->d_coeff[1]) * static_cast<double>(inverse_kT));  // KK_DOUBLE: truncated to an integer level
              if (maxlev > limlev) react_prob = 1.0;
              break;
            }
          case EXCHANGE:
            {
              if (r->d_coeff[4] < 0.0 && d_species[msp].rotdof > 0) {
                eccq = pre_etrans + mp->evib;
                maxlev = static_cast<int> (eccq * inverse_kT);
                if (static_cast<double>(eccq) > r->d_coeff[1]) {  // KK_DOUBLE: reaction coefficients are double
                  // sample into a local prob, not react_prob: react_prob feeds
                  //   the "fired" test below, and a rejected draw must not leave
                  //   a fractional value in it.  Mirrors ReactTCEQK::attempt()
                  KK_FLOAT prob = 0.0;
                  do {
                    iv = static_cast<int> (rand_gen.drand()*(maxlev+0.99999999));
                    KK_FLOAT evib = static_cast<KK_FLOAT> (iv / inverse_kT);
                    if (evib < eccq) prob = Kokkos::pow(static_cast<KK_FLOAT>(1.0)-evib/eccq,static_cast<KK_FLOAT>(1.5)-omega);
                    else prob = 0.0;
                  } while (static_cast<KK_FLOAT>(rand_gen.drand()) > prob);
                  ilevel = static_cast<int> (Kokkos::fabs(r->d_coeff[4]) * static_cast<double>(inverse_kT));  // KK_DOUBLE: truncated to an integer level
                  if (iv >= ilevel) react_prob = 1.0;
                }
              } else if (r->d_coeff[4] > 0.0 && d_species[msp].rotdof > 0) {
                eccq = pre_etrans + mp->evib;
                int mspec = r->d_products[0];
                if (d_species[mspec].rotdof < 2.0) mspec = r->d_products[1];
                eccq = static_cast<KK_FLOAT>(static_cast<double>(eccq) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double

                // trial levels are on the vibrational ladder of the product

                if (d_species[mspec].vibtemp[0] <= static_cast<KK_FLOAT>(0.0)) continue;
                maxlev = static_cast<int> (eccq / (boltz*d_species[mspec].vibtemp[0]));
                KK_FLOAT prob = 0.0;
                do {
                  iv = rand_gen.drand()*(maxlev+0.99999999);
                  KK_FLOAT evib = static_cast<KK_FLOAT> (iv * boltz*d_species[mspec].vibtemp[0]);
                  if (evib < eccq) prob = Kokkos::pow(static_cast<KK_FLOAT>(1.0)-evib/eccq,static_cast<KK_FLOAT>(1.5) - static_cast<KK_FLOAT>(r->d_coeff[6]));
                  else prob = 0.0;
                } while (static_cast<KK_FLOAT>(rand_gen.drand()) > prob);
                ilevel = static_cast<int> (Kokkos::fabs(r->d_coeff[4]/static_cast<double>(boltz)/  // KK_DOUBLE: truncated to an integer level
                                              static_cast<double>(d_species[mspec].vibtemp[0])));  // KK_DOUBLE: truncated to an integer level
                if (iv >= ilevel) react_prob = 1.0;
              }
              break;
            }
          default:
            Kokkos::abort("ReactTCEQKKokkos: Unknown outcome in reaction\n");
            break;
          }
        }
        if (react_prob > random_prob) fired = 1;
      }
    }

    if (fired) {
      Kokkos::atomic_inc(&d_tally_reactions[d_list[i]]);
      ip->ispecies = r->d_products[0];
      jp->ispecies = r->d_products[1];
      post_etotal = static_cast<KK_FLOAT>(static_cast<double>(pre_etotal) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double
      if (r->nproduct > 2) kspecies = r->d_products[2];
      else kspecies = -1;
      rand_pool.free_state(rand_gen);
      return d_list[i] + 1;
    }
  }

  rand_pool.free_state(rand_gen);
  return 0;
}

 protected:
  KK_FLOAT boltz;
  DAT::t_kkfloat_2d d_omega;     // VSS omega for each species pair
};

}

#endif
#endif
