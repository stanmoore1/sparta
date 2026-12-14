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

#include "fix_temp_rescale_kokkos.h"
#include "update.h"
#include "particle_kokkos.h"
#include "grid_kokkos.h"
#include "sparta_masks.h"

using namespace SPARTA_NS;

/* ---------------------------------------------------------------------- */

FixTempRescaleKokkos::FixTempRescaleKokkos(SPARTA *sparta, int narg, char **arg) :
  FixTempRescale(sparta, narg, arg)
{
  kokkos_flag = 1;
  execution_space = Device;
  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;
}

/* ---------------------------------------------------------------------- */

void FixTempRescaleKokkos::end_of_step()
{
  if (update->ntimestep % nevery) return;

  // set current t_target

  double delta = update->ntimestep - update->beginstep;
  if (delta != 0.0) delta /= update->endstep - update->beginstep;
  double t_target = tstart + delta * (tstop-tstart);

  // sort particles by grid cell if needed

  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;
  if (!particle_kk->sorted_kk) particle_kk->sort_kokkos();

  // 2 variants of thermostatting

  if (!aveflag) end_of_step_no_average(t_target);
  else end_of_step_average(t_target);
}

/* ----------------------------------------------------------------------
   current thermal temperature is calculated on a per-cell basis
---------------------------------------------------------------------- */

void FixTempRescaleKokkos::end_of_step_no_average(double t_target_in)
{
  t_target = t_target_in;

  // loop over grid cells and twice over particles in each cell
  // 1st pass: calc thermal temp via same logic as in ComputeThermalGrid
  // 2nd pass: rescale thermal velocity components

  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;
  particle_kk->sync(Device,PARTICLE_MASK|SPECIES_MASK);
  d_particles = particle_kk->k_particles.view_device();
  d_species = particle_kk->k_species.view_device();

  GridKokkos* grid_kk = (GridKokkos*) grid;
  d_cellcount = grid_kk->d_cellcount;
  d_plist = grid_kk->d_plist;

  int nglocal = grid->nlocal;

  copymode = 1;

  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagFixTempRescale_end_of_step_no_average>(0,nglocal),*this);

  copymode = 0;

  // the kernel rescaled the thermal velocities in place on the device
  particle_kk->modify(Device,PARTICLE_MASK);

  d_plist = {};
}

/* ---------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
void FixTempRescaleKokkos::operator()(TagFixTempRescale_end_of_step_no_average, const int &icell) const {

  // loop over grid cells with more than 1 particle

  KK_ACC_FLOAT totmass,mvx,mvy,mvz,mvsq;
  KK_FLOAT *v;

  const int count = d_cellcount[icell];
  if (count <= 1) return;

  totmass = 0.0;
  mvx = mvy = mvz = 0.0;
  mvsq = 0.0;

  // 1st pass: loop over particles in cell
  // 5 tallies per particle: Mass, mVx, mVy, mVz, mV^2

  for (int n = 0; n < count; n++) {
    const int ip = d_plist(icell,n);

    const int ispecies = d_particles[ip].ispecies;
    const KK_ACC_FLOAT mass = d_species[ispecies].mass;
    v = d_particles[ip].v;

    totmass += mass;
    mvx += mass*static_cast<KK_ACC_FLOAT>(v[0]);
    mvy += mass*static_cast<KK_ACC_FLOAT>(v[1]);
    mvz += mass*static_cast<KK_ACC_FLOAT>(v[2]);
    mvsq += mass * static_cast<KK_ACC_FLOAT>(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
  }

  // COM velocity of particles in grid cell

  const KK_ACC_FLOAT invtotmass = static_cast<KK_ACC_FLOAT>(1.0)/totmass;
  const KK_ACC_FLOAT vxcom = mvx * invtotmass;
  const KK_ACC_FLOAT vycom = mvy * invtotmass;
  const KK_ACC_FLOAT vzcom = mvz * invtotmass;

  // t_current = thermal T of particles in grid cell

  KK_ACC_FLOAT t_current = mvsq - (mvx*mvx + mvy*mvy + mvz*mvz)*invtotmass;
  t_current *= tprefactor/count;

  // vscale = scale factor for thermal velocity components

  const KK_ACC_FLOAT vscale = (t_current <= static_cast<KK_ACC_FLOAT>(0.0)) ? static_cast<KK_ACC_FLOAT>(1.0) : Kokkos::sqrt(t_target/t_current);
  const KK_FLOAT vscale_kk = static_cast<KK_FLOAT>(vscale);
  const KK_FLOAT vxcom_kk = static_cast<KK_FLOAT>(vxcom);
  const KK_FLOAT vycom_kk = static_cast<KK_FLOAT>(vycom);
  const KK_FLOAT vzcom_kk = static_cast<KK_FLOAT>(vzcom);

  // 2nd pass: loop over particles in cell
  // rescale thermal velocity components

  for (int n = 0; n < count; n++) {
    const int ip = d_plist(icell,n);
    const int ispecies = d_particles[ip].ispecies;
    const KK_ACC_FLOAT mass = d_species[ispecies].mass;
    v = d_particles[ip].v;

    v[0] = vscale_kk*(v[0]-vxcom_kk) + vxcom_kk;
    v[1] = vscale_kk*(v[1]-vycom_kk) + vycom_kk;
    v[2] = vscale_kk*(v[2]-vzcom_kk) + vzcom_kk;
  }
}

/* ----------------------------------------------------------------------
   current thermal temperature is averaged over all per-cell temperatures
---------------------------------------------------------------------- */

void FixTempRescaleKokkos::end_of_step_average(double t_target_in)
{
  t_target = t_target_in;

  // loop over grid cells and twice over particles in each cell
  // 1st pass: calc thermal temp via same logic as in ComputeThermalGrid
  // 2nd pass: rescale thermal velocity components

  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;
  particle_kk->sync(Device,PARTICLE_MASK|SPECIES_MASK);
  d_particles = particle_kk->k_particles.view_device();
  d_species = particle_kk->k_species.view_device();

  GridKokkos* grid_kk = (GridKokkos*) grid;
  d_cellcount = grid_kk->d_cellcount;
  d_plist = grid_kk->d_plist;
  d_cells = grid_kk->k_cells.view_device();
  grid_kk->sync(Device,CELL_MASK);

  int nglocal = grid->nlocal;

  // resize d_vcom if needed

  if (nglocal > maxgrid) {
    d_vcom = DAT::t_kkfloat_1d_3();
    maxgrid = nglocal + grid->nghost;
    d_vcom = DAT::t_kkfloat_1d_3("temp/rescale:d_vcom",maxgrid);
  }

  // loop over grid cells to compute thermal T of each
  // only unsplit and sub cells, skip split cells

  REDUCE current_mine;

  copymode = 1;

  Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagFixTempRescale_end_of_step_average1>(0,nglocal),*this,current_mine);

  double t_current_mine = current_mine.t;
  bigint n_current_mine = current_mine.n;

  // t_current = average of cellwise thermal T across all cells
  // n_current = total # of cells contributing to t_current

  double t_current;
  MPI_Allreduce(&t_current_mine,&t_current,1,MPI_DOUBLE,MPI_SUM,world);

  bigint n_current;
  MPI_Allreduce(&n_current_mine,&n_current,1,MPI_SPARTA_BIGINT,MPI_SUM,world);

  // t_current = cellwise averaged thermal T
  // scale all particles in all cells by vscale

  if (n_current) t_current /= n_current;
  if (t_current <= 0.0) vscale = 1.0;
  else vscale = sqrt(t_target/t_current);

  // loop over grid cells to rescale velocity of particles in each
  // single-particle cells are also rescaled, their d_vcom = 0.0

  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagFixTempRescale_end_of_step_average2>(0,nglocal),*this);

  copymode = 0;

  // the kernel rescaled the thermal velocities in place on the device
  particle_kk->modify(Device,PARTICLE_MASK);

  d_plist = {};
}

/* ---------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
void FixTempRescaleKokkos::operator()(TagFixTempRescale_end_of_step_average1, const int &icell, REDUCE &current_mine) const {

  KK_ACC_FLOAT totmass,mvx,mvy,mvz,mvsq;
  KK_ACC_FLOAT t_one;
  KK_FLOAT *v;

  if (d_cells[icell].nsplit > 1) return;

  const int count = d_cellcount[icell];
  totmass = 0.0;
  mvx = mvy = mvz = 0.0;
  mvsq = 0.0;

  // loop over particles in cell
  // 5 tallies per particle: Mass, mVx, mVy, mVz, mV^2

  for (int n = 0; n < count; n++) {
    const int ip = d_plist(icell,n);
    const int ispecies = d_particles[ip].ispecies;
    const KK_ACC_FLOAT mass = d_species[ispecies].mass;
    v = d_particles[ip].v;

    totmass += mass;
    mvx += mass*static_cast<KK_ACC_FLOAT>(v[0]);
    mvy += mass*static_cast<KK_ACC_FLOAT>(v[1]);
    mvz += mass*static_cast<KK_ACC_FLOAT>(v[2]);
    mvsq += mass * static_cast<KK_ACC_FLOAT>(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
  }

  // t_one = thermal T of particles in the cell
  // d_vcom = COM velocity of particle in the cell
  // if cell has <= 1 particle: set t_one = t_target, d_vcom = zero
  // likewise if t_one = 0.0: set t_one = t_target, d_vcom = zero
  //   corner case when all particles have same velocity

  if (count > static_cast<KK_FLOAT>(1.0)) {
    const KK_ACC_FLOAT invtotmass = static_cast<KK_ACC_FLOAT>(1.0)/totmass;
    t_one = mvsq - (mvx*mvx + mvy*mvy + mvz*mvz)*invtotmass;
    t_one *= tprefactor/count;
    d_vcom(icell,0) = static_cast<KK_FLOAT>(mvx * invtotmass);
    d_vcom(icell,1) = static_cast<KK_FLOAT>(mvy * invtotmass);
    d_vcom(icell,2) = static_cast<KK_FLOAT>(mvz * invtotmass);

  } else {
    t_one = t_target;
    d_vcom(icell,0) = d_vcom(icell,1) = d_vcom(icell,2) = 0.0;
  }

  if (t_one == static_cast<KK_ACC_FLOAT>(0.0)) {
    t_one = t_target;
    d_vcom(icell,0) = d_vcom(icell,1) = d_vcom(icell,2) = 0.0;
  }

  // accumulate thermal T over my cells

  current_mine.t += t_one;
  current_mine.n++;
}

/* ---------------------------------------------------------------------- */

KOKKOS_INLINE_FUNCTION
void FixTempRescaleKokkos::operator()(TagFixTempRescale_end_of_step_average2, const int &icell) const {

  const int count = d_cellcount[icell];
  if (count == 0) return;
  const KK_FLOAT vscale_kk = static_cast<KK_FLOAT>(vscale);

  // loop over particles in cell
  // rescale thermal velocity components

  for (int n = 0; n < count; n++) {
    const int ip = d_plist(icell,n);
    const int ispecies = d_particles[ip].ispecies;
    const KK_ACC_FLOAT mass = d_species[ispecies].mass;
    KK_FLOAT* v = d_particles[ip].v;

    v[0] = vscale_kk*(v[0]-d_vcom(icell,0)) + d_vcom(icell,0);
    v[1] = vscale_kk*(v[1]-d_vcom(icell,1)) + d_vcom(icell,1);
    v[2] = vscale_kk*(v[2]-d_vcom(icell,2)) + d_vcom(icell,2);
  }
}
