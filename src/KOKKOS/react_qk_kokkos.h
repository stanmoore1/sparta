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

ReactStyle(qk/kk,ReactQKKokkos)

#else

#ifndef SPARTA_REACT_QK_KOKKOS_H
#define SPARTA_REACT_QK_KOKKOS_H

#include "math.h"
#include "react_bird_kokkos.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

class ReactQKKokkos : public ReactBirdKokkos {
 public:
  ReactQKKokkos(class SPARTA *, int, char **);
  ReactQKKokkos(class SPARTA* sparta) : ReactBirdKokkos(sparta) {copy = 1;}
  void init();
  int attempt(Particle::OnePart *, Particle::OnePart *,
              double, double, double, double &, int &) {return 0;}

  enum{DISSOCIATION,EXCHANGE,IONIZATION,RECOMBINATION};   // other files

/* ----------------------------------------------------------------------
   quantum-kinetic (QK) reaction attempt, device version
   mirrors ReactQK::attempt(); supports DISSOCIATION and EXCHANGE
   recomb args are accepted for a uniform collide dispatch but unused (QK has
   no recombination)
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

  const KK_FLOAT pre_ave_rotdof = (d_species[isp].rotdof + d_species[jsp].rotdof)/static_cast<KK_FLOAT>(2.0);
  const KK_FLOAT omega = d_omega(isp,jsp);

  const int n = d_reactions(isp,jsp).n;
  if (n == 0) return 0;
  auto& d_list = d_reactions(isp,jsp).d_list;

  KK_FLOAT react_prob = 0.0;
  rand_type rand_gen = rand_pool.get_state();
  const KK_FLOAT random_prob = static_cast<KK_FLOAT>(rand_gen.drand());

  for (int i = 0; i < n; i++) {
    OneReactionKokkos *r = &d_rlist[d_list[i]];

    const KK_FLOAT pre_etotal = pre_etrans + pre_erot + pre_evib;

    KK_FLOAT ecc = pre_etrans;
    if (pre_ave_rotdof > static_cast<KK_FLOAT>(0.1)) ecc += pre_erot*static_cast<KK_FLOAT>(r->d_coeff[0])/pre_ave_rotdof;

    // cover cases where coeff[1] != -coeff[4], same as ReactQK::attempt()

    KK_FLOAT e_excess;
    if (r->d_coeff[1] > -r->d_coeff[4]) e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) - r->d_coeff[1]);  // KK_DOUBLE: reaction coefficients are double
    else e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double
    if (e_excess <= static_cast<KK_FLOAT>(0.0)) continue;

    // QK model uses vibrational state of the molecule
    // use R1 (dissociating species) if it vibrates, else the other reactant
    // R1 may be either I or J since reaction list includes both orders
    // mirrors ReactQK::attempt()

    OnePartKK *mp = ip;
    OnePartKK *op = jp;
    if (ip->ispecies != r->d_reactants[0]) {
      mp = jp;
      op = ip;
    }
    if (d_species[mp->ispecies].vibtemp[0] <= static_cast<KK_FLOAT>(0.0)) mp = op;
    const int msp = mp->ispecies;
    if (d_species[msp].vibtemp[0] <= static_cast<KK_FLOAT>(0.0)) continue;

    const KK_FLOAT inverse_kT = static_cast<KK_FLOAT>(1.0) / (boltz * d_species[msp].vibtemp[0]);

    int iv = 0,ilevel,maxlev,limlev;

    switch (r->type) {
    case DISSOCIATION:
      {
        ecc = pre_etrans + mp->evib;
        maxlev = static_cast<int> (ecc * inverse_kT);
        limlev = static_cast<int> (Kokkos::fabs(r->d_coeff[1]) * static_cast<double>(inverse_kT));  // KK_DOUBLE: truncated to an integer level
        if (maxlev > limlev) react_prob = 1.0;
        break;
      }
    case EXCHANGE:
      {
        if (r->d_coeff[4] < 0.0 && d_species[msp].rotdof > 0) {

          // endothermic reaction

          ecc = pre_etrans + mp->evib;
          maxlev = static_cast<int> (ecc * inverse_kT);
          if (static_cast<double>(ecc) > r->d_coeff[1]) {  // KK_DOUBLE: reaction coefficients are double
            // sample into a local prob, not react_prob: react_prob is the
            //   reaction probability this function returns on, and a rejected
            //   draw must not leave a fractional value in it (or carry one
            //   into the next reaction).  Mirrors ReactQK::attempt()
            KK_FLOAT prob = 0.0;
            do {
              iv = static_cast<int> (rand_gen.drand()*(maxlev+0.99999999));
              KK_FLOAT evib = static_cast<KK_FLOAT> (iv / inverse_kT);
              if (evib < ecc) prob = Kokkos::pow(static_cast<KK_FLOAT>(1.0)-evib/ecc,static_cast<KK_FLOAT>(1.5)-omega);
              else prob = 0.0;
            } while (static_cast<KK_FLOAT>(rand_gen.drand()) > prob);

            ilevel = static_cast<int> (Kokkos::fabs(r->d_coeff[4]) * static_cast<double>(inverse_kT));  // KK_DOUBLE: truncated to an integer level
            if (iv >= ilevel) react_prob = 1.0;
          }

        } else if (r->d_coeff[4] > 0.0 && d_species[msp].rotdof > 0) {

          ecc = pre_etrans + mp->evib;

          // mspec = post-collision molecular species

          int mspec = r->d_products[0];
          if (d_species[mspec].rotdof < 2.0) mspec = r->d_products[1];

          // trial levels are on the vibrational ladder of the product molecule

          if (d_species[mspec].vibtemp[0] <= static_cast<KK_FLOAT>(0.0)) continue;

          ecc = static_cast<KK_FLOAT>(static_cast<double>(ecc) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double
          maxlev = static_cast<int> (ecc / (boltz * d_species[mspec].vibtemp[0]));
          KK_FLOAT prob = 0.0;
          do {
            iv = rand_gen.drand()*(maxlev+0.99999999);
            KK_FLOAT evib = static_cast<KK_FLOAT> (iv * boltz*d_species[mspec].vibtemp[0]);
            if (evib < ecc) prob = Kokkos::pow(static_cast<KK_FLOAT>(1.0)-evib/ecc,static_cast<KK_FLOAT>(1.5) - static_cast<KK_FLOAT>(r->d_coeff[6]));
            else prob = 0.0;
          } while (static_cast<KK_FLOAT>(rand_gen.drand()) > prob);

          ilevel = static_cast<int> (Kokkos::fabs(r->d_coeff[4]/static_cast<double>(boltz)/  // KK_DOUBLE: truncated to an integer level
                                        static_cast<double>(d_species[mspec].vibtemp[0])));  // KK_DOUBLE: truncated to an integer level
          if (iv >= ilevel) react_prob = 1.0;
        }

        break;
      }
    default:
      Kokkos::abort("ReactQKKokkos: Unknown outcome in reaction\n");
      break;
    }

    if (react_prob > random_prob) {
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
