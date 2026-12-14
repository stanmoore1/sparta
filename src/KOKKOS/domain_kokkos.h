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

#ifndef SPARTA_DOMAIN_KOKKOS_H
#define SPARTA_DOMAIN_KOKKOS_H

#include "domain.h"
#include "kokkos_type.h"

namespace SPARTA_NS {

enum{XLO,XHI,YLO,YHI,ZLO,ZHI,INTERIOR};         // several files
enum{PERIODIC,OUTFLOW,REFLECT,SURFACE,AXISYM};  // several files


class DomainKokkos : public Domain {
 public:

  DomainKokkos(class SPARTA *);
  ~DomainKokkos();

/* ----------------------------------------------------------------------
   particle ip hits global boundary on face in icell
   called by Update::move()
   xnew = final position of particle at end of move
   return boundary type of global boundary
   return reaction = index of reaction (1 to N) that took place, 0 = no reaction
   if needed, update particle x,v,xnew due to collision
------------------------------------------------------------------------- */

  KOKKOS_INLINE_FUNCTION
  int collide_kokkos(OnePartKK *&ip, int face, KK_POS_FLOAT* lo, KK_POS_FLOAT* hi, KK_POS_FLOAT *xnew,
                     /*double &dtremain,*/ int &reaction) const
  {
    //jp = NULL;
    reaction = 0;

    switch (bflag[face]) {

      // outflow boundary, particle deleted by caller

      case OUTFLOW:
        return OUTFLOW;

      // periodic boundary
      // set x to be on periodic box face
      // adjust xnew by periodic box length

      case PERIODIC:
      {
        KK_POS_FLOAT *x = ip->x;

        switch (face) {
        case XLO:
          x[0] = static_cast<KK_POS_FLOAT>(boxhi[0]);
          xnew[0] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[0]) + xprd);  // KK_DOUBLE: periodic shift
          break;
        case XHI:
          x[0] = static_cast<KK_POS_FLOAT>(boxlo[0]);
          xnew[0] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[0]) - xprd);  // KK_DOUBLE: periodic shift
          break;
        case YLO:
          x[1] = static_cast<KK_POS_FLOAT>(boxhi[1]);
          xnew[1] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[1]) + yprd);  // KK_DOUBLE: periodic shift
          break;
        case YHI:
          x[1] = static_cast<KK_POS_FLOAT>(boxlo[1]);
          xnew[1] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[1]) - yprd);  // KK_DOUBLE: periodic shift
          break;
        case ZLO:
          x[2] = static_cast<KK_POS_FLOAT>(boxhi[2]);
          xnew[2] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[2]) + zprd);  // KK_DOUBLE: periodic shift
          break;
        case ZHI:
          x[2] = static_cast<KK_POS_FLOAT>(boxlo[2]);
          xnew[2] = static_cast<KK_POS_FLOAT>(static_cast<double>(xnew[2]) - zprd);  // KK_DOUBLE: periodic shift
          break;
        }

        // with single precision positions the shifted xnew can round to
        //   just outside the box face the particle re-entered through
        //   (float(boxhi) - prd != boxlo), and the particle would then be
        //   wrapped back and forth across the periodic boundary forever;
        //   keep it inside, which only moves it by round-off

        if constexpr (std::is_same_v<KK_POS_FLOAT,float>) {
          const int dim = face/2;
          if (face % 2 && xnew[dim] < static_cast<KK_POS_FLOAT>(boxlo[dim]))
            xnew[dim] = static_cast<KK_POS_FLOAT>(boxlo[dim]);
          else if (!(face % 2) && xnew[dim] > static_cast<KK_POS_FLOAT>(boxhi[dim]))
            xnew[dim] = static_cast<KK_POS_FLOAT>(boxhi[dim]);
        }

        return PERIODIC;
      }

      // specular reflection boundary
      // adjust xnew and velocity

      case REFLECT:
      {
        KK_FLOAT *v = ip->v;
        //double *lo = grid->cells[icell].lo;
        //double *hi = grid->cells[icell].hi;
        int dim = face / 2;

        if (face % 2 == 0) {
          xnew[dim] = lo[dim] + (lo[dim]-xnew[dim]);
          v[dim] = -v[dim];
        } else {
          xnew[dim] = hi[dim] - (xnew[dim]-hi[dim]);
          v[dim] = -v[dim];

          // xnew == hi is outside the cell, so step it just inside

          if (xnew[dim] >= hi[dim]) xnew[dim] = nextafter(hi[dim],lo[dim]);
        }

        return REFLECT;
      }

      // axisymmetric axis: reflect v[1] (see Domain::collide)

      case AXISYM:
      {
        ip->v[1] = -ip->v[1];
        return REFLECT;
      }

    }

    return 0;
  };

/* ----------------------------------------------------------------------
   undo the periodic remapping of particle coords
     performed by a previous call to collide()
   called by Update::move() if unable to move particle to a new cell
     that contains the remapped coords
------------------------------------------------------------------------- */
  KOKKOS_INLINE_FUNCTION
  void uncollide_kokkos(int face, KK_POS_FLOAT *x) const
  {
    switch (face) {
    case XLO:
      x[0] = static_cast<KK_POS_FLOAT>(boxlo[0]);
      break;
    case XHI:
      x[0] = static_cast<KK_POS_FLOAT>(boxhi[0]);
      break;
    case YLO:
      x[1] = static_cast<KK_POS_FLOAT>(boxlo[1]);
      break;
    case YHI:
      x[1] = static_cast<KK_POS_FLOAT>(boxhi[1]);
      break;
    case ZLO:
      x[2] = static_cast<KK_POS_FLOAT>(boxlo[2]);
      break;
    case ZHI:
      x[2] = static_cast<KK_POS_FLOAT>(boxhi[2]);
      break;
    }
  };

};

}

#endif

/* ERROR/WARNING messages:

*/
