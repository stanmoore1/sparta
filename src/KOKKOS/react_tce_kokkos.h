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

ReactStyle(tce/kk,ReactTCEKokkos)

#else

#ifndef SPARTA_REACT_TCE_KOKKOS_H
#define SPARTA_REACT_TCE_KOKKOS_H

#include "math.h"
#include "react_bird_kokkos.h"
#include "kokkos_type.h"
#include "update.h"

namespace SPARTA_NS {

class ReactTCEKokkos : public ReactBirdKokkos {
 public:
  ReactTCEKokkos(class SPARTA *, int, char **);
  ReactTCEKokkos(class SPARTA* sparta) : ReactBirdKokkos(sparta) {copy = 1;}
  void init();
  int attempt(Particle::OnePart *, Particle::OnePart *,
              double, double, double, double &, int &) {return 0;}

/* ---------------------------------------------------------------------- */

// the Newton solve for the vibrational temperature is done in double
//   precision: exp(vibtemp/Tvib) overflows single precision for
//   vibtemp/Tvib > 88, and the absolute tolerance on Tvib is below single
//   precision resolution for Tvib > 1000 K; it is called only when a
//   reaction is attempted

typedef double tce_float;  // KK_DOUBLE: see comment above

KOKKOS_INLINE_FUNCTION
tce_float bird_Evib(const int& nmode, const tce_float& Tvib,
                 const KK_FLOAT vibtemp[],
                 const tce_float& Evib) const
{
  // Comutes f for Newton's search method outlined in newtonTvib()

  tce_float f = -Evib;
  const tce_float kb = static_cast<tce_float>(boltz);

  for (int i = 0; i < nmode; i++) {
    const tce_float vti = static_cast<tce_float>(vibtemp[i]);
    f += (((kb*vti)/(Kokkos::exp(vti/Tvib)-1)));
  }

  return f;
}

/* ---------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
tce_float bird_dEvib(const int& nmode, const tce_float& Tvib, const KK_FLOAT vibtemp[]) const
{
  // Comutes df for Newton's search method

  tce_float df = 0.0;
  const tce_float kb = static_cast<tce_float>(boltz);

  for (int i = 0; i < nmode; i++) {
    const tce_float vti = static_cast<tce_float>(vibtemp[i]);
    const tce_float vti2 = vti * vti;
    const tce_float Tvib2 = Tvib * Tvib;
    const tce_float k1 = vti/Tvib;
    const tce_float ek1 = Kokkos::exp(k1);
    const tce_float k2 = ek1 - static_cast<tce_float>(1.0);
    const tce_float k22 = k2 * k2;
    df += (vti2*kb*ek1)/(Tvib2*k22);
  }

  return df;
}

/* ---------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
tce_float newtonTvib(const int &nmode, const tce_float& Evib, const KK_FLOAT vibTemp[],
               const tce_float &Tvib0,
               const tce_float &tol,
               const int& nmax) const
{
  // Function for converting vibrational energy to vibrational temperature
  // Computes Tvib assuming the vibrational energy levels occupy a simple harmonic oscillator (SHO) spacing
  // Search for Tvib begins at some initial value "Tvib0" until the search reaches a tolerance level "tol"

  // Uses Newton's method to solve for a vibrational temperature given a
  // distribution of vibrational energy levels

  tce_float Tvib_prev;

  // f and df are computed for Newton's search
  tce_float f = bird_Evib(nmode,Tvib0,vibTemp,Evib);
  tce_float df = bird_dEvib(nmode,Tvib0,vibTemp);

  // Update guess for Tvib and compute error
  tce_float Tvib = Tvib0 - (f/df);
  tce_float err = Kokkos::fabs(Tvib-Tvib0);

  int i = 2;

  // Continue to search for Tvib until the error is greater than the tolerance:
  while((err >= tol) && (i <= nmax))
  {
    Tvib_prev = Tvib;

    f = bird_Evib(nmode,Tvib,vibTemp,Evib);
    df = bird_dEvib(nmode,Tvib,vibTemp);

    Tvib = Tvib_prev-(f/df);
    err = Kokkos::fabs(Tvib-Tvib_prev);

    i++;
  }

  return Tvib;
}
/* ---------------------------------------------------------------------- */

enum{NONE,DISCRETE,SMOOTH};
enum{DISSOCIATION,EXCHANGE,IONIZATION,RECOMBINATION};   // other files

/* ----------------------------------------------------------------------
   TCE probability of reaction d_list[i] for this collision, uncapped
   0.0 for a reaction that is skipped (energetically impossible, or a
     recombination without the matching 3rd particle)
   draws at most the one random number ushare of rotational_share_kk(),
     shared by all reactions of the collision, so attempt_kk() can call it
     again in its second pass and get the same value
------------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
double channel_prob_kk(int i, OnePartKK *ip, OnePartKK *jp,  // KK_DOUBLE: TCE probability is computed in double
                       KK_FLOAT pre_etrans, KK_FLOAT pre_erot, KK_FLOAT pre_evib,
                       KK_FLOAT pre_ave_rotdof, int recomb_species,
                       double recomb_density,  // KK_DOUBLE: recombination density
                       const t_species_1d_const &d_species,
                       rand_type &rand_gen, KK_FLOAT &ushare) const
{
  const int isp = ip->ispecies;
  const int jsp = jp->ispecies;
  const KK_FLOAT ievib = ip->evib;
  const KK_FLOAT jevib = jp->evib;
  auto& d_list = d_reactions(isp,jsp).d_list;
  const OneReactionKokkos *r = &d_rlist[d_list[i]];

  KK_FLOAT zi = 0.0;
  KK_FLOAT zj = 0.0;
  int avei = 0;
  int avej = 0;
  KK_FLOAT iTvib = 0.0;
  KK_FLOAT jTvib = 0.0;

  // ignore energetically impossible reactions

  const KK_FLOAT pre_etotal = pre_etrans + pre_erot + pre_evib;

  // two options for total energy in TCE model
  // 0: partialEnergy = true: rDOF model
  // 1: partialEnergy = false: TCE: Rotation + Vibration

  // average DOFs participating in the reaction

  KK_FLOAT ecc,z;
  KK_FLOAT e_excess = 0.0;

  if (partialEnergy) {
    ecc = pre_etrans;
    z = static_cast<KK_FLOAT>(r->d_coeff[0]);
    if (pre_ave_rotdof > static_cast<KK_FLOAT>(0.1))
      ecc += pre_erot*rotational_share_kk(z,pre_ave_rotdof,ushare,rand_gen);
  } else {
    ecc = pre_etotal;
    z = pre_ave_rotdof;
  }

  // Cover cases where coeff[1].neq.coeff[4]

  if (r->d_coeff[1]>((-1)*r->d_coeff[4])) e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) - r->d_coeff[1]);  // KK_DOUBLE: reaction coefficients are double
  else e_excess = static_cast<KK_FLOAT>(static_cast<double>(ecc) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double
  if (e_excess <= static_cast<KK_FLOAT>(0.0)) return 0.0;

  if (!partialEnergy) {

     if (vibstyle == SMOOTH) z += (d_species[isp].vibdof + d_species[jsp].vibdof)/static_cast<KK_FLOAT>(2.0);
     else if (vibstyle == DISCRETE) {
          //Instantaneous z for diatomic molecules
          if (d_species[isp].nvibmode == 1) {
              // discrete evib = level*boltz*vibtemp, round to nearest
              //   so roundoff does not drop a level
              avei = static_cast<int>
                      (static_cast<double>(ievib / (boltz * d_species[isp].vibtemp[0])) + static_cast<double>(0.5));  // KK_DOUBLE: truncated to an integer level
              if (avei > 0) zi = static_cast<KK_FLOAT>(2.0) * avei * Kokkos::log(static_cast<KK_FLOAT>(1.0) / avei + static_cast<KK_FLOAT>(1.0));
              else zi = 0.0;
          } else if (d_species[isp].nvibmode > 1) {
              if (ievib < static_cast<KK_FLOAT>(1e-26) ) zi = 0.0; //Low Energy Cut-Off to prevent nan solutions to newtonTvib
              //Instantaneous T for polyatomic
              else {
                iTvib = static_cast<KK_FLOAT>(newtonTvib(d_species[isp].nvibmode,static_cast<tce_float>(ievib),
                  d_species[isp].vibtemp,3000,1e-4,1000));
                zi = (2 * ievib)/(boltz * iTvib);
              }
          } else zi = 0.0;

          if (d_species[jsp].nvibmode == 1) {
              // discrete evib = level*boltz*vibtemp, round to nearest
              //   so roundoff does not drop a level
              avej = static_cast<int>
                      (static_cast<double>(jevib / (boltz * d_species[jsp].vibtemp[0])) + static_cast<double>(0.5));  // KK_DOUBLE: truncated to an integer level
              if (avej > 0) zj = static_cast<KK_FLOAT>(2.0) * avej * Kokkos::log(static_cast<KK_FLOAT>(1.0) / avej + static_cast<KK_FLOAT>(1.0));
              else zj = 0.0;
          } else if (d_species[jsp].nvibmode > 1) {
              if (jevib < static_cast<KK_FLOAT>(1e-26)) zj = 0.0;
              else {
                jTvib = static_cast<KK_FLOAT>(newtonTvib(d_species[jsp].nvibmode,static_cast<tce_float>(jevib),
                  d_species[jsp].vibtemp,3000,1e-4,1000));
                zj = (2 * jevib)/(boltz * jTvib);
              }
          } else zj = 0.0;

          if (isnan(zi) || isnan(zj) || zi < 0 || zj < 0) Kokkos::abort("Root-Finding Error\n");
          z += static_cast<KK_FLOAT>(0.5) * (zi+zj);
     }
  }

  // compute probability of reaction
  // gamma function denominator is non-positive if the temperature
  //   exponent is below the TCE bound, then it is clamped to 1.0e-6
  //   and the reaction rate is incorrect, warned about at init by
  //   ReactBird::check_tce_bounds()

  switch (r->type) {
  case DISSOCIATION:
  case IONIZATION:
  case EXCHANGE:
    {
      return r->d_coeff[2] *
        Kokkos::tgamma(static_cast<double>(z)+static_cast<double>(2.5)-r->d_coeff[5]) /  // KK_DOUBLE: TCE probability is computed in double
        MAX(static_cast<double>(1.0e-6),  // KK_DOUBLE: TCE probability is computed in double
            Kokkos::tgamma(static_cast<double>(z)+r->d_coeff[3]+static_cast<double>(1.5))) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(ecc)-r->d_coeff[1],r->d_coeff[3]-1+r->d_coeff[5]) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(1.0)-r->d_coeff[1]/static_cast<double>(ecc),  // KK_DOUBLE: TCE probability is computed in double
            static_cast<double>(z)+static_cast<double>(1.5)-r->d_coeff[5]);  // KK_DOUBLE: TCE probability is computed in double
    }

  case RECOMBINATION:
    {
      // skip if no 3rd particle chosen by Collide::collisions()
      //   this includes effect of boost factor to skip recomb reactions
      // check if this recomb reaction is the same one
      //   that the 3rd particle species maps to, else skip it
      // this effectively skips all recombinations reactions
      //   if selected a 3rd particle species that matches none of them
      // scale probability by boost factor to restore correct stats

      if (recomb_species < 0) return 0.0;
      auto& d_sp2recomb = d_reactions(isp,jsp).d_sp2recomb;
      if (d_sp2recomb[recomb_species] != d_list[i]) return 0.0;

      // the pow(ecc-coeff[1],...) factor extends to the general recombination case
      //   with non-zero activation energy
      return recomb_boost * recomb_density * r->d_coeff[2] *
        Kokkos::tgamma(static_cast<double>(z)+static_cast<double>(2.5)-r->d_coeff[5]) /  // KK_DOUBLE: TCE probability is computed in double
        MAX(static_cast<double>(1.0e-6),  // KK_DOUBLE: TCE probability is computed in double
            Kokkos::tgamma(static_cast<double>(z)+r->d_coeff[3]+static_cast<double>(1.5))) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(ecc)-r->d_coeff[1],r->d_coeff[3]-1+r->d_coeff[5]) *  // KK_DOUBLE: TCE probability is computed in double
        Kokkos::pow(static_cast<double>(1.0)-r->d_coeff[1]/static_cast<double>(ecc),  // KK_DOUBLE: TCE probability is computed in double
            static_cast<double>(z)+static_cast<double>(1.5)-r->d_coeff[5]);  // KK_DOUBLE: TCE probability is computed in double
    }

  default:
    //error->one(FLERR,"Unknown outcome in reaction");
    //d_error_flag() = 1;
    Kokkos::abort("ReactTCEKokkos: Unknown outcome in reaction\n");
    break;
  }

  return 0.0;
}

KOKKOS_INLINE_FUNCTION
int attempt_kk(OnePartKK *ip, OnePartKK *jp,
         KK_FLOAT pre_etrans, KK_FLOAT pre_erot, KK_FLOAT pre_evib,
         KK_FLOAT &post_etotal, int &kspecies,
         int &recomb_species, double &recomb_density, const t_species_1d_const &d_species) const  // KK_DOUBLE: recombination density
{
  const int isp = ip->ispecies;
  const int jsp = jp->ispecies;

  const KK_FLOAT pre_ave_rotdof = (d_species[isp].rotdof + d_species[jsp].rotdof)/static_cast<KK_FLOAT>(2.0);

  const int n = d_reactions(isp,jsp).n;
  if (n == 0) return 0;
  auto& d_list = d_reactions(isp,jsp).d_list;

  // random number to compare to the cumulative reaction probabilities

  // the state is kept until return for rotational_share_kk()

  rand_type rand_gen = rand_pool.get_state();
  const double random_prob = rand_gen.drand();  // KK_DOUBLE: selects a reaction from cumulative probabilities
  KK_FLOAT ushare = -1.0;

  const KK_FLOAT pre_etotal = pre_etrans + pre_erot + pre_evib;

  // pass 1: each reaction's probability, capped at 1, summed over the
  //   pair's reactions; select the first reaction whose cumulative
  //   probability exceeds random_prob, unless the sum exceeds 1
  // same as ReactTCE::attempt()
  // a probability < 0 or > 1 is flagged for a once-per-run host warning,
  //   the lowest such reaction index via d_prob_big = nlist - index,
  //   so 0 means none; the atomics run only for such a reaction

  double total_prob = 0.0;  // KK_DOUBLE: cumulative probability selects a reaction
  int isel = -1;

  for (int i = 0; i < n; i++) {
    double react_prob = channel_prob_kk(i,ip,jp,pre_etrans,pre_erot,pre_evib,  // KK_DOUBLE: TCE probability
                                        pre_ave_rotdof,recomb_species,
                                        recomb_density,d_species,
                                        rand_gen,ushare);
    if (react_prob < static_cast<double>(0.0)) Kokkos::atomic_or(&d_prob_warn(),1);  // KK_DOUBLE: TCE probability
    int capped = 0;
    if (react_prob > static_cast<double>(1.0)) {  // KK_DOUBLE: TCE probability
      react_prob = 1.0;
      capped = 1;
    }
    const double before = total_prob;  // KK_DOUBLE: cumulative probability
    total_prob += react_prob;
    if (capped || (before <= static_cast<double>(1.0) && total_prob > static_cast<double>(1.0))) {  // KK_DOUBLE: cumulative probability
      Kokkos::atomic_or(&d_prob_warn(),2);
      Kokkos::atomic_max(&d_prob_big(),nlist - d_list[i]);
    }
    if (isel < 0 && total_prob > random_prob) isel = i;
  }

  // pass 2: if the summed probability exceeds 1, the collision reacts and
  //   each reaction is selected in proportion to its probability,
  //   recomputing the same capped probabilities

  if (total_prob > static_cast<double>(1.0)) {  // KK_DOUBLE: cumulative probability
    const double target = random_prob*total_prob;  // KK_DOUBLE: cumulative probability
    double cum = 0.0;  // KK_DOUBLE: cumulative probability
    isel = -1;
    for (int i = 0; i < n; i++) {
      double react_prob = channel_prob_kk(i,ip,jp,pre_etrans,pre_erot,pre_evib,  // KK_DOUBLE: TCE probability
                                          pre_ave_rotdof,recomb_species,
                                          recomb_density,d_species,
                                          rand_gen,ushare);
      if (react_prob > static_cast<double>(1.0)) react_prob = 1.0;  // KK_DOUBLE: TCE probability
      cum += react_prob;
      if (react_prob > static_cast<double>(0.0)) isel = i;     // round-off fallback: last live one; KK_DOUBLE
      if (cum > target) break;
    }
  }

  rand_pool.free_state(rand_gen);

  if (isel < 0) return 0;

  // selected reaction occurs
  // reset species of I,J and optional K to product species
  // J particle can be destroyed in recombination reaction, set species = -1
  // K particle can be created in a dissociation or ionization reaction,
  //   set its kspecies, parent will create it
  // important NOTE:
  //   does not matter what order I,J reactants are in compared
  //     to order the reactants are listed in the reaction file
  //   for two reasons:
  //   a) list of N possible reactions above includes all reactions
  //      that I,J species are in, regardless of order
  //   b) properties of pre-reaction state, stored in precoln,
  //      as computed by setup_collision(),
  //      and used by perform_collision() after reaction has taken place,
  //      only store combined properties of I,J,
  //      nothing that is I-specific or J-specific

  const OneReactionKokkos *r = &d_rlist[d_list[isel]];
  Kokkos::atomic_inc(&d_tally_reactions[d_list[isel]]);

  // with compute_chem_rates the reaction is tallied but not performed

  if (computeChemRates) return 0;

  ip->ispecies = r->d_products[0];

  switch (r->type) {
  case DISSOCIATION:
  case IONIZATION:
  case EXCHANGE:
    {
      jp->ispecies = r->d_products[1];
      break;
    }
  case RECOMBINATION:
    {
      // always destroy 2nd reactant species

      jp->ispecies = -1;
      break;
    }
  }

  if (r->nproduct > 2) kspecies = r->d_products[2];
  else kspecies = -1;

  post_etotal = static_cast<KK_FLOAT>(static_cast<double>(pre_etotal) + r->d_coeff[4]);  // KK_DOUBLE: reaction coefficients are double

  // return reaction from 1 to N

  return d_list[isel] + 1;
}

/* ---------------------------------------------------------------------- */

 protected:
  int vibstyle;
  KK_FLOAT boltz;

  DAT::tdual_int_scalar k_error_flag;
  DAT::t_int_scalar d_error_flag;
  HAT::t_int_scalar h_error_flag;
};

}

#endif
#endif

/* ERROR/WARNING messages:

*/
