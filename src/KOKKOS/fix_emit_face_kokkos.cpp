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

#include "stdlib.h"
#include "string.h"
#include "fix_emit_face_kokkos.h"
#include "update.h"
#include "domain.h"
#include "region.h"
#include "grid.h"
#include "surf.h"
#include "particle.h"
#include "mixture.h"
#include "comm.h"
#include "modify.h"
#include "geometry.h"
#include "input.h"
#include "random_knuth.h"
#include "math_const.h"
#include "memory_kokkos.h"
#include "error.h"
#include "kokkos_type.h"
#include "particle_kokkos.h"
#include "grid_kokkos.h"
#include "fix_emit_kokkos.h"
#include "sparta_masks.h"
#include "variable.h"
#include "Kokkos_Random.hpp"

using namespace SPARTA_NS;
using namespace MathConst;

enum{XLO,XHI,YLO,YHI,ZLO,ZHI,INTERIOR};         // same as Domain
enum{PERIODIC,OUTFLOW,REFLECT,SURFACE,AXISYM};  // same as Domain
enum{UNKNOWN,OUTSIDE,INSIDE,OVERLAP};           // same as Grid
enum{PKEEP,PINSERT,PDONE,PDISCARD,PENTRY,PEXIT,PSURF};   // several files
enum{NCHILD,NPARENT,NUNKNOWN,NPBCHILD,NPBPARENT,NPBUNKNOWN,NBOUND};  // Grid
enum{NOSUBSONIC,PTBOTH,PONLY};

#define DELTATASK 256
#define TEMPLIMIT 1.0e5

#define VAL_1(X) X
#define VAL_2(X) VAL_1(X), VAL_1(X)

/* ----------------------------------------------------------------------
   insert particles in grid cells with faces touching inflow boundaries
------------------------------------------------------------------------- */

FixEmitFaceKokkos::FixEmitFaceKokkos(SPARTA *sparta, int narg, char **arg) :
  FixEmitFace(sparta, narg, arg),
  rand_pool(12345 + comm->me
#ifdef SPARTA_KOKKOS_EXACT
            , sparta
#endif
            ),
  particle_kk_copy(sparta)
{
  kokkos_flag = 1;
  execution_space = Device;
  datamask_read = EMPTY_MASK;
  datamask_modify = EMPTY_MASK;

  region_flag = 0;
  nregion_token = 0;
}

/* ---------------------------------------------------------------------- */

FixEmitFaceKokkos::~FixEmitFaceKokkos()
{
  if (copymode) return;

#ifdef SPARTA_KOKKOS_EXACT
  rand_pool.destroy();
#endif

  // the per-task vectors point into Kokkos DualViews, not into new[] memory,
  //   and tasks itself is the host half of k_tasks: a NULL tasks keeps
  //   ~FixEmitFace() from freeing either.  Do not clear the per-task pointers
  //   through tasks first: the run leaves k_tasks claimed on the device, so
  //   that would write the stale host side, and it is not needed

  tasks = NULL;
}

/* ---------------------------------------------------------------------- */

void FixEmitFaceKokkos::init()
{
  // the Kokkos kernel pair draws every task's insertion count before it
  //   generates any particle: the offset scan has to know all the counts
  //   before the candidate arrays can be sized.  That is the order of the
  //   host's two-pass loop, not its default one-pass loop, so under
  //   SPARTA_KOKKOS_EXACT, where the point is a bit-for-bit match against the
  //   non-Kokkos run, refuse to run without twopass, as fix
  //   emit/face/file/kk does.  Outside SPARTA_KOKKOS_EXACT the random
  //   streams differ anyway

#ifdef SPARTA_KOKKOS_EXACT
  if (!twopass)
    error->all(FLERR,"Fix emit/face/kk requires the twopass keyword "
               "under SPARTA_KOKKOS_EXACT: without it the Kokkos and "
               "non-Kokkos runs consume random numbers in a different order "
               "and will not produce the same particles");
#endif

  k_tasks.sync_host();
  if (perspecies) k_ntargetsp.sync_host();
  if (subsonic_style == PONLY) k_vscale.sync_host();

  FixEmitFace::init();

  k_tasks.modify_host();
  if (perspecies) k_ntargetsp.modify_host();
  if (subsonic_style == PONLY) k_vscale.modify_host();

#ifndef SPARTA_KOKKOS_EXACT
  rand_pool = decltype(rand_pool)(kokkos_rand_pool_seed(random,comm->me));
#else
  rand_pool.init(random);
#endif

  k_mix_vscale = DAT::ttransform_kkfloat_1d("mix_vscale", nspecies);
  k_cummulative = DAT::ttransform_kkfloat_1d("cummulative", nspecies);
  k_mspecies = DAT::tdual_int_1d("mspecies", nspecies);
  k_fraction = DAT::ttransform_kkfloat_1d("fraction", nspecies);

  d_mix_vscale = k_mix_vscale.view_device();
  d_cummulative = k_cummulative.view_device();
  d_mspecies = k_mspecies.view_device();
  d_fraction = k_fraction.view_device();

  auto h_mix_vscale = k_mix_vscale.view_host();
  auto h_cummulative = k_cummulative.view_host();
  auto h_mspecies = k_mspecies.view_host();
  auto h_fraction = k_fraction.view_host();

  for (int isp = 0; isp < nspecies; ++isp) {
    h_mix_vscale(isp) = (subsonic_style == PTBOTH) ? vscale_sub[isp] :
      particle->mixture[imix]->vscale[isp];
    h_cummulative(isp) = particle->mixture[imix]->cummulative[isp];
    h_mspecies(isp) = particle->mixture[imix]->species[isp];
    h_fraction(isp) = particle->mixture[imix]->fraction[isp];
  }

  k_mix_vscale.modify_host();
  k_cummulative.modify_host();
  k_mspecies.modify_host();
  k_fraction.modify_host();
  // the region is fixed for the run; flatten it once here rather than
  //   rebuilding and re-uploading the token stream in perform_task()

  flatten_region();

}

/* ----------------------------------------------------------------------
   create tasks for one grid cell
   add them to tasks list and increment ntasks
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::create_tasks()
{
  k_tasks.sync_host();
  if (perspecies) k_ntargetsp.sync_host();
  if (subsonic_style == PONLY) k_vscale.sync_host();

  FixEmitFace::create_tasks();

  k_tasks.modify_host();
  if (perspecies) k_ntargetsp.modify_host();
  if (subsonic_style == PONLY) k_vscale.modify_host();
}

/* ----------------------------------------------------------------------
   flatten the region to a device-resident postfix token stream, so the
   emit kernel needs no virtual dispatch and no typed copy per region style.
   the stream carries each sub-region's interior/exterior sense and the
   composite's own, so nothing else needs to be passed along.
   see region_prim_kokkos.h

   a region is fixed for the duration of a run -- Region exposes no move or
   rotate, and "region" is an input command -- so this runs from init()
   rather than from perform_task(), which would rebuild the stream on the
   host and re-upload it every step
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::flatten_region()
{
  region_flag = 0;
  nregion_token = 0;
  if (region) {
    KokkosBase* region_kkbase = dynamic_cast<KokkosBase*>(region);
    if (!region->kokkos_flag || !region_kkbase)
      error->all(FLERR,"KOKKOS package does not (yet) support chosen region style");
    nregion_token = region_kkbase->flatten_region_kokkos(k_region_tokens);
    if (nregion_token <= 0)
      error->all(FLERR,"KOKKOS package does not (yet) support chosen region style");
    d_region_tokens = k_region_tokens.view_device();
    region_flag = 1;
  }
}

/* ---------------------------------------------------------------------- */

void FixEmitFaceKokkos::perform_task()
{
  // if global timestep was reset since tasks were created (e.g. fix dt/reset),
  //   rescale non-subsonic insertion counts which are proportional to dt

  if (!subsonic && update->dt != dt) {
    double dtratio = update->dt / dt;
    k_tasks.sync_host();
    if (perspecies) k_ntargetsp.sync_host();
    for (int i = 0; i < ntask; i++) {
      tasks[i].ntarget *= dtratio;
      if (perspecies)
        for (int isp = 0; isp < nspecies; isp++) tasks[i].ntargetsp[isp] *= dtratio;
      if (tasks[i].ntarget >= MAXSMALLINT)
        error->one(FLERR,"Fix emit/face insertion count exceeds 32-bit int");
    }
    k_tasks.modify_host();
    if (perspecies) k_ntargetsp.modify_host();
  }

  dt = update->dt;
  auto l_dimension = this->dimension;
  auto l_subsonic_style = this->subsonic_style;

  // if subsonic, re-compute particle inflow counts for each task
  // also computes current per-task temp_thermal and vstream

  if (subsonic) subsonic_inflow();

  // if modulate variable set, evaluate it as prefactor for this timestep

  prefactor = 1.0;
  if (modvar) {
    prefactor = input->variable->compute_equal(imodvar);
    if (prefactor < 0.0) error->all(FLERR,"Fix emit/face modulation < 0.0");
  }

  // insert particles for each task = cell/face pair
  // ntarget/ninsert is either perspecies or for all species

  // copy needed task data to device
  // the kernels below read d_tasks whether or not perspecies is set, so tasks
  //   is synced unconditionally and ntargetsp in addition, the same shape as
  //   the second copy further down this routine.  The if/else this replaces
  //   left tasks unsynced under perspecies and was only harmless because that
  //   later copy covered it

  k_tasks.sync_device();
  if (perspecies) k_ntargetsp.sync_device();

  auto ninsert_dim1 = perspecies ? nspecies : 1;
  const bigint nninsert = static_cast<bigint> (ntask) * ninsert_dim1;
  if (nninsert > MAXSMALLINT)
    error->one(FLERR,"Per-processor emit count is too big");
  if (d_ninsert.extent(0) < nninsert)
    d_ninsert = DAT::t_int_1d("ninsert", nninsert);

  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagFixEmitFace_ninsert>(0,ntask),*this);
  copymode = 0;

  int ncands;
  d_task2cand = offset_scan(d_ninsert, ncands);

  if (ncands == 0) return;

  // for one particle:
  //   x = random position on face
  //   v = randomized thermal velocity + vstream
  //       first stage: normal dimension (ndim)
  //       second stage: parallel dimensions (pdim,qdim)

  // double while loop until randomized particle velocity meets 2 criteria
  // inner do-while loop:
  //   v = vstream-component + vthermal is into simulation box
  //   see Bird 1994, p 425
  // outer do-while loop:
  //   shift Maxwellian distribution by stream velocity component
  //   see Bird 1994, p 259, eq 12.5

  if (d_x.extent(0) < ncands || d_x.extent(1) < l_dimension)
    d_x = DAT::t_kkpos_2d_big("x", ncands, l_dimension);

  if (d_task.extent(0) < ncands) {
    d_beta_un  = DAT::t_kkfloat_1d("beta_un", ncands);
    d_theta    = DAT::t_kkfloat_1d("theta", ncands);
    d_vr       = DAT::t_kkfloat_1d("vr", ncands);
    d_erot     = DAT::t_kkfloat_1d("erot", ncands);
    d_evib     = DAT::t_kkfloat_1d("evib", ncands);
    d_dtremain = DAT::t_kkpos_1d("dtremain", ncands);
    d_id       = DAT::t_int_1d("id", ncands);
    d_isp      = DAT::t_int_1d("isp", ncands);
    d_task     = DAT::t_int_1d("task", ncands);
    d_keep     = DAT::t_int_1d("keep", ncands);
  }
  Kokkos::deep_copy(d_keep,0); // needs to be initialized with zeros

  auto ld_x        = d_x       ;
  auto ld_beta_un  = d_beta_un ;
  auto ld_theta    = d_theta   ;
  auto ld_vr       = d_vr      ;
  auto ld_erot     = d_erot    ;
  auto ld_evib     = d_evib    ;
  auto ld_dtremain = d_dtremain;
  auto ld_id       = d_id      ;
  auto ld_isp      = d_isp     ;
  auto ld_task     = d_task    ;
  auto ld_keep     = d_keep    ;

  // copy needed task data to device

  k_tasks.sync_device();
  if (perspecies) k_ntargetsp.sync_device();
  if (subsonic_style == PONLY) k_vscale.sync_device();
  auto ld_tasks = d_tasks;
  auto ld_vscale = d_vscale;

  // copy needed mixture data to device

  k_mix_vscale.sync_device();
  k_mspecies.sync_device();
  k_cummulative.sync_device();

  auto ld_mix_vscale = d_mix_vscale;
  auto ld_mspecies = d_mspecies;

  ParticleKokkos* particle_kk = ((ParticleKokkos*)particle);
  particle_kk->update_class_variables();
  particle_kk_copy.copy(particle_kk);

  // flatten the region to a device-resident postfix token stream, so the
  //   kernel below needs no virtual dispatch and no typed copy per region
  //   style.  the stream carries each sub-region's interior/exterior sense
  //   and the composite's own, so nothing else needs to be passed along.
  //   see region_prim_kokkos.h


  int nsingle_reduce = 0;
  copymode = 1;
  Kokkos::parallel_reduce(Kokkos::RangePolicy<DeviceType, TagFixEmitFace_perform_task>(0,ntask),*this,nsingle_reduce);
  copymode = 0;
  nsingle += nsingle_reduce;

  int nnew;
  auto ld_cands2new = offset_scan(d_keep, nnew);

  auto particleKK = dynamic_cast<ParticleKokkos*>(particle);
  auto nlocal_before = particleKK->nlocal;
  particleKK->grow(nnew);
  particleKK->sync(SPARTA_NS::Device, PARTICLE_MASK);
  auto ld_particles = particleKK->k_particles.view_device();

  Kokkos::parallel_for(ncands, SPARTA_LAMBDA(int cand) {
    if (!ld_keep(cand)) return;

    double *normal,*vstream;  // KK_DOUBLE: Task data is double

    auto i = ld_task(cand);
    Task task_i = ld_tasks(i);

    const int pcell = task_i.pcell;
    const int ndim = task_i.ndim;
    const int pdim = task_i.pdim;
    const int qdim = task_i.qdim;
    normal = task_i.normal;
    vstream = task_i.vstream;

    auto isp = ld_isp(cand);

    auto vscale_val = (l_subsonic_style == PONLY) ?
      static_cast<KK_FLOAT>(ld_vscale(i, isp)) : ld_mix_vscale(isp);

    auto ispecies = ld_mspecies(isp);

    KK_POS_FLOAT x[3];
    for (int d = 0; d < l_dimension; ++d) x[d] = ld_x(cand, d);
    for (int d = l_dimension; d < 3; ++d) x[d] = 0;

    auto beta_un = ld_beta_un(cand);

    auto theta = ld_theta(cand);
    auto vr = ld_vr(cand);
    auto erot = ld_erot(cand);
    auto evib = ld_evib(cand);
    auto id = ld_id(cand);
    auto dtremain = ld_dtremain(cand);

    KK_FLOAT v[3];
    v[ndim] = beta_un*vscale_val*static_cast<KK_FLOAT>(normal[ndim]) +
      static_cast<KK_FLOAT>(vstream[ndim]);
    v[pdim] = vr * Kokkos::sin(theta) + static_cast<KK_FLOAT>(vstream[pdim]);
    v[qdim] = vr * Kokkos::cos(theta) + static_cast<KK_FLOAT>(vstream[qdim]);

    auto inew = ld_cands2new(cand);
    auto ilocal = nlocal_before + inew;

    ParticleKokkos::add_particle_kokkos(ld_particles,ilocal,
        id,ispecies,pcell,x,v,erot,evib);

    ld_particles(ilocal).flag = PINSERT;
    ld_particles(ilocal).dtremain = dtremain;
  });
  particleKK->nlocal = nlocal_before + nnew;

  // the inserted particles are not in the per-cell lists of a prior sort,
  //   so invalidate them, as Particle::add_particle() does on the host;
  //   otherwise a later subsonic emit fix in the same step reuses a d_plist
  //   that is missing them

  if (nnew) {
    particleKK->sorted = 0;
    particleKK->sorted_kk = 0;
  }
  particleKK->modify(SPARTA_NS::Device, PARTICLE_MASK);
  particleKK->zero_custom_kokkos(nlocal_before,particleKK->nlocal);

  if (modify->n_update_custom) {
    auto h_keep = Kokkos::create_mirror_view(d_keep);
    auto h_task = Kokkos::create_mirror_view(d_task);
    Kokkos::deep_copy(h_keep, d_keep);
    Kokkos::deep_copy(h_task, d_task);

    // copy needed task data to host

    k_tasks.sync_host();

    auto h_cands2new = Kokkos::create_mirror_view(ld_cands2new);
    Kokkos::deep_copy(h_cands2new, ld_cands2new);
    for (int cand = 0; cand < ncands; ++cand) {
      if (!h_keep(cand)) continue;

      auto task = h_task(cand);

      auto temp_thermal = tasks[task].temp_thermal;
      auto temp_rot = tasks[task].temp_rot;
      auto temp_vib = tasks[task].temp_vib;
      auto vstream = tasks[task].vstream;

      auto inew = h_cands2new(cand);
      auto ilocal = nlocal_before + inew;

      modify->update_custom(ilocal,temp_thermal,
          temp_rot,temp_vib,vstream);
    }
  }
}

KOKKOS_INLINE_FUNCTION
void FixEmitFaceKokkos::operator()(TagFixEmitFace_ninsert, const int &i) const
{
  int ninsert;

  rand_type rand_gen = rand_pool.get_state();

  if (perspecies) {
    for (int isp = 0; isp < nspecies; isp++) {
      auto ntarget = prefactor*d_ntargetsp(i,isp) + static_cast<double>(rand_gen.drand());  // KK_DOUBLE: truncated to an integer count
      ninsert = static_cast<int> (ntarget);
      d_ninsert(i * nspecies + isp) = ninsert;
    }
  } else {
    if (np == static_cast<double>(0.0)) {  // KK_DOUBLE: host count
      auto ntarget = prefactor*d_tasks(i).ntarget + static_cast<double>(rand_gen.drand());  // KK_DOUBLE: truncated to an integer count
      ninsert = static_cast<int> (ntarget);
    } else {
      ninsert = npertask;
      if (i >= nthresh) ninsert++;
      if (npremain_pertask > 0.0)
        ninsert += static_cast<int> (npremain_pertask + rand_gen.drand());
    }
    d_ninsert(i) = ninsert;
  }

  rand_pool.free_state(rand_gen);
}

KOKKOS_INLINE_FUNCTION
void FixEmitFaceKokkos::operator()(TagFixEmitFace_perform_task, const int &i, int &nsingle) const
{
  double *lo,*hi,*normal,*vstream;  // KK_DOUBLE: Task data is double

  rand_type rand_gen = rand_pool.get_state();

  Task task_i = d_tasks(i);

  lo = task_i.lo;
  hi = task_i.hi;
  normal = task_i.normal;

  const KK_FLOAT temp_rot = static_cast<KK_FLOAT>(task_i.temp_rot);
  const KK_FLOAT temp_vib = static_cast<KK_FLOAT>(task_i.temp_vib);
  vstream = task_i.vstream;

  auto indot = vstream[0]*normal[0] + vstream[1]*normal[1] + vstream[2]*normal[2];

  if (perspecies) {
    for (int isp = 0; isp < nspecies; isp++) {
      auto vscale_val = (subsonic_style == PONLY) ?
        static_cast<KK_FLOAT>(d_vscale(i, isp)) : d_mix_vscale(isp);

      auto ispecies = d_mspecies[isp];
      auto ninsert = d_ninsert(i * nspecies + isp);
      auto start = d_task2cand(i * nspecies + isp);
      auto scosine = static_cast<KK_FLOAT>(indot) / vscale_val;

      int nactual = 0;
      for (int m = 0; m < ninsert; m++) {
        auto cand = start + m;
        KK_POS_FLOAT x[3];
        x[0] = static_cast<KK_POS_FLOAT>(lo[0]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
          static_cast<KK_POS_FLOAT>(hi[0]-lo[0]);
        if (axisymmetric)
          x[1] = Kokkos::sqrt(static_cast<KK_POS_FLOAT>(lo[1]*lo[1]) +
                      static_cast<KK_POS_FLOAT>(rand_gen.drand()) * static_cast<KK_POS_FLOAT>(hi[1]*hi[1]-lo[1]*lo[1]));
        else x[1] = static_cast<KK_POS_FLOAT>(lo[1]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
          static_cast<KK_POS_FLOAT>(hi[1]-lo[1]);
        if (dimension == 3) x[2] = static_cast<KK_POS_FLOAT>(lo[2]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
          static_cast<KK_POS_FLOAT>(hi[2]-lo[2]);
        else x[2] = 0.0;

        if (region_flag &&
            !region_match_kk(d_region_tokens,nregion_token,
                             x[0],x[1],x[2])) continue;

        nactual++;
        d_keep(cand) = 1;
        d_task(cand) = i;
        d_isp(cand) = isp;
        for (int d = 0; d < dimension; ++d) d_x(cand, d) = x[d];

        KK_FLOAT beta_un, normalized_distbn_fn;
        do {
          do beta_un = (static_cast<KK_FLOAT>(6.0)*static_cast<KK_FLOAT>(rand_gen.drand()) - static_cast<KK_FLOAT>(3.0));
          while (beta_un + scosine < static_cast<KK_FLOAT>(0.0));
          normalized_distbn_fn = static_cast<KK_FLOAT>(2.0) * (beta_un + scosine) /
            (scosine + Kokkos::sqrt(scosine*scosine + static_cast<KK_FLOAT>(2.0))) *
            Kokkos::exp(static_cast<KK_FLOAT>(0.5) + (static_cast<KK_FLOAT>(0.5)*scosine)*(scosine-Kokkos::sqrt(scosine*scosine + static_cast<KK_FLOAT>(2.0))) -
                beta_un*beta_un);
        } while (normalized_distbn_fn < static_cast<KK_FLOAT>(rand_gen.drand()));

        d_beta_un(cand) = beta_un;

        d_theta(cand) = static_cast<KK_FLOAT>(MY_2PI) * static_cast<KK_FLOAT>(rand_gen.drand());
        d_vr(cand) = vscale_val * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
        d_erot(cand) = particle_kk_copy.obj.erot(ispecies,temp_rot,rand_gen);
        d_evib(cand) = particle_kk_copy.obj.evib(ispecies,temp_vib,rand_gen);
        d_id(cand) = MAXSMALLINT*rand_gen.drand();
        d_dtremain(cand) = static_cast<KK_POS_FLOAT>(dt) * static_cast<KK_POS_FLOAT>(rand_gen.drand());
      }
      nsingle += nactual;
    }
  } else {
    auto ninsert = d_ninsert(i);
    auto start = d_task2cand(i);

    int nactual = 0;
    for (int m = 0; m < ninsert; m++) {
      auto cand = start + m;
      const double rn = rand_gen.drand(); // KK_DOUBLE: selects an index, can round to 1 in float
      int isp = 0;
      while (static_cast<double>(d_cummulative[isp]) < rn) isp++;  // KK_DOUBLE: cumulative distribution
      auto vscale_val = (subsonic_style == PONLY) ?
        static_cast<KK_FLOAT>(d_vscale(i, isp)) : d_mix_vscale(isp);
      auto ispecies = d_mspecies[isp];
      auto scosine = static_cast<KK_FLOAT>(indot) / vscale_val;

      KK_POS_FLOAT x[3];
      x[0] = static_cast<KK_POS_FLOAT>(lo[0]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
        static_cast<KK_POS_FLOAT>(hi[0]-lo[0]);
      if (axisymmetric)
        x[1] = Kokkos::sqrt(static_cast<KK_POS_FLOAT>(lo[1]*lo[1]) +
                    static_cast<KK_POS_FLOAT>(rand_gen.drand()) * static_cast<KK_POS_FLOAT>(hi[1]*hi[1]-lo[1]*lo[1]));
      else x[1] = static_cast<KK_POS_FLOAT>(lo[1]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
        static_cast<KK_POS_FLOAT>(hi[1]-lo[1]);
      if (dimension == 3) x[2] = static_cast<KK_POS_FLOAT>(lo[2]) + static_cast<KK_POS_FLOAT>(rand_gen.drand()) *
        static_cast<KK_POS_FLOAT>(hi[2]-lo[2]);
      else x[2] = 0.0;

      if (region_flag &&
          !region_match_kk(d_region_tokens,nregion_token,
                           x[0],x[1],x[2])) continue;

      nactual++;
      d_keep(cand) = 1;
      d_task(cand) = i;
      d_isp(cand) = isp;
      for (int d = 0; d < dimension; ++d) d_x(cand, d) = x[d];

      KK_FLOAT beta_un, normalized_distbn_fn;
      do {
        do {
          beta_un = (static_cast<KK_FLOAT>(6.0)*static_cast<KK_FLOAT>(rand_gen.drand()) - static_cast<KK_FLOAT>(3.0));
        } while (beta_un + scosine < static_cast<KK_FLOAT>(0.0));
        normalized_distbn_fn = static_cast<KK_FLOAT>(2.0) * (beta_un + scosine) /
          (scosine + Kokkos::sqrt(scosine*scosine + static_cast<KK_FLOAT>(2.0))) *
          Kokkos::exp(static_cast<KK_FLOAT>(0.5) + (static_cast<KK_FLOAT>(0.5)*scosine)*(scosine-Kokkos::sqrt(scosine*scosine + static_cast<KK_FLOAT>(2.0))) -
              beta_un*beta_un);
      } while (normalized_distbn_fn < static_cast<KK_FLOAT>(rand_gen.drand()));

      d_beta_un(cand) = beta_un;

      d_theta(cand) = static_cast<KK_FLOAT>(MY_2PI) * static_cast<KK_FLOAT>(rand_gen.drand());
      d_vr(cand) = vscale_val * Kokkos::sqrt(-Kokkos::log(static_cast<KK_FLOAT>(drand_open(rand_gen))));
      d_erot(cand) = particle_kk_copy.obj.erot(ispecies,temp_rot,rand_gen);
      d_evib(cand) = particle_kk_copy.obj.evib(ispecies,temp_vib,rand_gen);
      d_id(cand) = MAXSMALLINT*rand_gen.drand();
      d_dtremain(cand) = static_cast<KK_POS_FLOAT>(dt) * static_cast<KK_POS_FLOAT>(rand_gen.drand());
    }

    nsingle += nactual;
  }

  rand_pool.free_state(rand_gen);
}

/* ----------------------------------------------------------------------
   recalculate task properties based on subsonic BC
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::subsonic_inflow()
{
  // for grid cells that are part of tasks:
  // calculate local nrho, vstream, and thermal temperature
  // if needed sort particles for grid cells with tasks

  subsonic_sort();
  subsonic_grid();

  // recalculate particle insertion counts for each task
  // recompute mixture vscale, since depends on temp_thermal

  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;
  particle_kk->sync(Device,SPECIES_MASK);
  d_species_all = particle_kk->k_species.view_device();

  GridKokkos* grid_kk = (GridKokkos*) grid;
  grid_kk->sync(Device,CINFO_MASK);
  d_cinfo = grid_kk->k_cinfo.view_device();

  k_tasks.sync_device();
  if (perspecies) k_ntargetsp.sync_device();
  k_mspecies.sync_device();
  k_fraction.sync_device();

  boltz = update->boltz;

  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagFixEmitFace_subsonic_inflow>(0,ntask),*this);
  copymode = 0;

  k_tasks.modify_device();
  if (perspecies) k_ntargetsp.modify_device();
}

KOKKOS_INLINE_FUNCTION
void FixEmitFaceKokkos::operator()(TagFixEmitFace_subsonic_inflow, const int &i) const
{
  double *vstream = d_tasks(i).vstream;  // KK_DOUBLE: Task data is double
  double *normal = d_tasks(i).normal;  // KK_DOUBLE: Task data is double
  const KK_FLOAT indot = static_cast<KK_FLOAT>(vstream[0]*normal[0] + vstream[1]*normal[1] +
    vstream[2]*normal[2]);

  const KK_FLOAT area = static_cast<KK_FLOAT>(d_tasks(i).area);
  const KK_FLOAT nrho = static_cast<KK_FLOAT>(d_tasks(i).nrho);
  const KK_FLOAT temp_thermal = static_cast<KK_FLOAT>(d_tasks(i).temp_thermal);
  const int icell = d_tasks(i).icell;

  KK_FLOAT ntarget = 0.0;
  for (int isp = 0; isp < nspecies; isp++) {
    const KK_ACC_FLOAT mass = d_species_all[d_mspecies[isp]].mass;
    const KK_FLOAT vscale = static_cast<KK_FLOAT>(Kokkos::sqrt(static_cast<double>(2.0) * boltz *  // KK_DOUBLE: species mass
      static_cast<double>(temp_thermal) / mass));  // KK_DOUBLE: species mass
    KK_FLOAT ntargetsp = mol_inflow_kokkos(indot,vscale,d_fraction[isp]);
    ntargetsp = static_cast<KK_FLOAT>(static_cast<double>(ntargetsp) *  // KK_DOUBLE: insertion count
      (static_cast<double>(nrho*area)*dt / fnum));  // KK_DOUBLE: insertion count
    ntargetsp = static_cast<KK_FLOAT>(static_cast<double>(ntargetsp) /  // KK_DOUBLE: insertion count
      d_cinfo[icell].weight);
    ntarget += ntargetsp;
    if (perspecies) d_ntargetsp(i,isp) = static_cast<KK_ACC_FLOAT>(ntargetsp);
  }
  d_tasks(i).ntarget = static_cast<double>(ntarget);  // KK_DOUBLE: Task data is double
  if (ntarget >= MAXSMALLINT)
    Kokkos::abort("Fix emit/face subsonic insertion count exceeds 32-bit int");
}

/* ----------------------------------------------------------------------
   sort particles into grid cells on device
   same compressed per-cell particle lists as built for collisions,
   used in lieu of the linked lists built by FixEmitFace::subsonic_sort()
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::subsonic_sort()
{
  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;

  // sorted_kk mirrors the host Particle::sorted flag the non-Kokkos path
  //   tests here.  Record it BEFORE sorting: like the non-Kokkos
  //   subsonic_sort(), a sort done on behalf of this fix builds a list that
  //   is walked in decreasing particle index, while an already-sorted list
  //   is walked in increasing index.

  // like the non-Kokkos subsonic_sort(), which builds private lists and
  //   leaves Particle::sorted untouched, do not leave sorted_kk set:
  //   particles this fix then inserts are not in d_plist, so a later
  //   subsonic fix this step must re-sort (move resets it anyway)

  plist_descending = !particle_kk->sorted_kk;
  if (!particle_kk->sorted_kk) {
    particle_kk->sort_kokkos();
    particle_kk->sorted_kk = 0;
  }
}

/* ----------------------------------------------------------------------
   compute number density, thermal temperature, stream velocity
   only for grid cells associated with a task
   first compute for grid cells, then adjust due to boundary conditions
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::subsonic_grid()
{
  ParticleKokkos* particle_kk = (ParticleKokkos*) particle;
  particle_kk->sync(Device,PARTICLE_MASK|SPECIES_MASK);
  d_particles = particle_kk->k_particles.view_device();
  d_species_all = particle_kk->k_species.view_device();

  // refresh particle_kk_copy since particle data structures may
  //   have changed since the last copy, e.g. by sort or grow

  particle_kk->update_class_variables();
  particle_kk_copy.copy(particle_kk);

  GridKokkos* grid_kk = (GridKokkos*) grid;
  grid_kk->sync(Device,CINFO_MASK);
  d_cinfo = grid_kk->k_cinfo.view_device();
  d_plist = grid_kk->d_plist;
  d_cellcount = grid_kk->d_cellcount;

  k_tasks.sync_device();
  if (subsonic_style == PONLY) {
    k_vscale.sync_device();
    k_mspecies.sync_device();
  }

  boltz = update->boltz;
  temp_thermal_mix = particle->mixture[imix]->temp_thermal;

  // only track max thermal temp until the one-time warning has fired
  // avoids a per-step device->host fence once subsonic_warning is set

  if (!subsonic_warning) {
    if (d_tempmax.data() == nullptr)
      d_tempmax = DAT::t_kkfloat_scalar("emit/face:tempmax");
    Kokkos::deep_copy(d_tempmax,0.0);
  }

  copymode = 1;
  Kokkos::parallel_for(Kokkos::RangePolicy<DeviceType, TagFixEmitFace_subsonic_grid>(0,ntask),*this);
  copymode = 0;

  k_tasks.modify_device();
  if (subsonic_style == PONLY) k_vscale.modify_device();

  // release references to reduce memory use

  d_particles = t_particle_1d();
  d_species_all = t_species_1d();
  d_plist = {};
  d_cellcount = {};
  d_cinfo = {};

  // test if any task has invalid thermal temperature for first time

  if (!subsonic_warning) {
    KK_FLOAT tempmax_kk = 0.0;
    Kokkos::deep_copy(tempmax_kk,d_tempmax);
    const double tempmax = static_cast<double>(tempmax_kk);
    int temp_exceed_flag = 0;
    if (tempmax > TEMPLIMIT) temp_exceed_flag = 1;
    subsonic_warning = subsonic_temperature_check(temp_exceed_flag,tempmax);
  }
}

KOKKOS_INLINE_FUNCTION
void FixEmitFaceKokkos::operator()(TagFixEmitFace_subsonic_grid, const int &i) const
{
  const int icell = d_tasks(i).pcell;
  const int np = d_cellcount(icell);

  // accumulate needed per-particle quantities
  // mv = mass*velocity terms, masstot = total mass
  // gamma = rotational/tranlational DOFs

  KK_ACC_FLOAT mv[4];
  mv[0] = mv[1] = mv[2] = mv[3] = 0.0;
  KK_ACC_FLOAT masstot = 0.0;
  KK_FLOAT gamma = 0.0;

  // d_plist orders particles by increasing index.  The non-Kokkos path walks
  // whichever linked list is current: the one Particle::sort() builds (head =
  // lowest index, so INcreasing order) when the particles were already
  // sorted, else the one subsonic_sort() builds itself (head = highest index,
  // so DEcreasing order).  For SPARTA_KOKKOS_EXACT match that order so the
  // per-cell moment sums are bit-identical (serial, single thread, host).

#ifdef SPARTA_KOKKOS_EXACT
  const int nbeg = plist_descending ? np-1 : 0;
  const int nend = plist_descending ? -1 : np;
  const int ninc = plist_descending ? -1 : 1;
  for (int n = nbeg; n != nend; n += ninc) {
#else
  for (int n = 0; n < np; n++) {
#endif
    const int ip = d_plist(icell,n);
    const int ispecies = d_particles[ip].ispecies;
    const KK_ACC_FLOAT mass = d_species_all[ispecies].mass;
    const KK_FLOAT *v = d_particles[ip].v;
    mv[0] += mass*static_cast<KK_ACC_FLOAT>(v[0]);
    mv[1] += mass*static_cast<KK_ACC_FLOAT>(v[1]);
    mv[2] += mass*static_cast<KK_ACC_FLOAT>(v[2]);
    mv[3] += mass * static_cast<KK_ACC_FLOAT>(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
    masstot += mass;
    gamma += static_cast<KK_FLOAT>(1.0) + static_cast<KK_FLOAT>(2.0) / (static_cast<KK_FLOAT>(3.0) + d_species_all[ispecies].rotdof);
  }

  // compute/store nrho, 3 temps, vstream for task
  // also vscale for PONLY
  // if sound speed = 0.0 due to <= 1 particle in cell or
  //   all particles having COM velocity, set via mixture properties

  double *vstream = d_tasks(i).vstream;  // KK_DOUBLE: Task data is double
  if (np) {
    vstream[0] = mv[0] / masstot;
    vstream[1] = mv[1] / masstot;
    vstream[2] = mv[2] / masstot;
  } else vstream[0] = vstream[1] = vstream[2] = 0.0;

  KK_ACC_FLOAT temp_thermal_cell;

  if (subsonic_style == PTBOTH) {
    d_tasks(i).nrho = nsubsonic;
    temp_thermal_cell = tsubsonic;

  } else {
    const KK_ACC_FLOAT nrho_cell = np * fnum * d_cinfo[icell].weight / d_cinfo[icell].volume;
    const KK_ACC_FLOAT massrho_cell = masstot * fnum * d_cinfo[icell].weight / d_cinfo[icell].volume;
    if (np > 1) {
      const KK_ACC_FLOAT ke = mv[3]/np -
        (mv[0]*mv[0] + mv[1]*mv[1] + mv[2]*mv[2])/np/masstot;
      temp_thermal_cell = tprefactor * ke;
      // thermal ke negligible vs total ke (all particles at COM velocity):
      // ke is pure roundoff of either sign, treat cell as cold
      if (ke <= static_cast<KK_ACC_FLOAT>(1.0e-10) * mv[3]/np) temp_thermal_cell = 0.0;
    } else temp_thermal_cell = temp_thermal_mix;

    const KK_ACC_FLOAT press_cell = nrho_cell * boltz * temp_thermal_cell;
    KK_ACC_FLOAT soundspeed_cell;
    const KK_ACC_FLOAT mass_cell = np ? masstot / np : mass_mixture;
    if (np && temp_thermal_cell > static_cast<KK_ACC_FLOAT>(0.0)) {
      const KK_ACC_FLOAT gamma_cell = static_cast<KK_ACC_FLOAT>(gamma / np);
      soundspeed_cell = Kokkos::sqrt(gamma_cell*boltz*temp_thermal_cell / mass_cell);
    } else soundspeed_cell = soundspeed_mixture;

    d_tasks(i).nrho = nrho_cell +
      (psubsonic - press_cell) / (soundspeed_cell*soundspeed_cell*mass_cell);
    temp_thermal_cell = psubsonic / (boltz * d_tasks(i).nrho);
    if (!subsonic_warning && temp_thermal_cell > static_cast<KK_ACC_FLOAT>(TEMPLIMIT))
      Kokkos::atomic_max(&d_tempmax(),static_cast<KK_FLOAT>(temp_thermal_cell));

    if (np && massrho_cell*soundspeed_cell > static_cast<KK_ACC_FLOAT>(0.0)) {
      const int ndim = d_tasks(i).ndim;
      const KK_FLOAT sign = static_cast<KK_FLOAT>(d_tasks(i).normal[ndim]);
      vstream[ndim] += static_cast<KK_ACC_FLOAT>(sign) *
        (psubsonic - press_cell) / (massrho_cell*soundspeed_cell);
    }

    for (int m = 0; m < nspecies; m++) {
      const int ispecies = d_mspecies[m];
      d_vscale(i,m) = Kokkos::sqrt(static_cast<KK_ACC_FLOAT>(2.0) * boltz * temp_thermal_cell /
                           d_species_all[ispecies].mass);
    }
  }

  d_tasks(i).temp_thermal = temp_thermal_cell;
  d_tasks(i).temp_rot = d_tasks(i).temp_vib = temp_thermal_cell;
}

/* ----------------------------------------------------------------------
   grow task list
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::grow_task()
{
  ntaskmax += DELTATASK;

  k_tasks.sync_host();
  k_tasks.modify_host(); // force resize on host
  memoryKK->grow_kokkos(k_tasks,tasks,ntaskmax,"emit/surf:tasks");
  d_tasks = k_tasks.view_device();

  // allocate vectors in each new task or set to NULL

  if (perspecies) {
    k_ntargetsp.sync_host();
    k_ntargetsp.modify_host(); // force resize on host
    k_ntargetsp.resize(ntaskmax,nspecies);
    d_ntargetsp = k_ntargetsp.view_device();
    for (int i = 0; i < ntaskmax; i++)
      tasks[i].ntargetsp = &k_ntargetsp.view_host()(i,0);
  }

  if (subsonic_style == PONLY) {
    k_vscale.sync_host();
    k_vscale.modify_host(); // force resize on host
    k_vscale.resize(ntaskmax,nspecies);
    d_vscale = k_vscale.view_device();
    for (int i = 0; i < ntaskmax; i++)
      tasks[i].vscale = &k_vscale.view_host()(i,0);
  }
}

/* ----------------------------------------------------------------------
   reallocate nspecies arrays
------------------------------------------------------------------------- */

void FixEmitFaceKokkos::realloc_nspecies()
{
  if (perspecies) {
    k_ntargetsp = DAT::ttransform_kkacc_2d_lr("emit/face:ntargetsp",ntaskmax,nspecies);
    d_ntargetsp = k_ntargetsp.view_device();
    for (int i = 0; i < ntaskmax; i++)
      tasks[i].ntargetsp = &k_ntargetsp.view_host()(i,0);
  }
  if (subsonic_style == PONLY) {
    k_vscale = DAT::ttransform_kkacc_2d_lr("emit/face:vscale",ntaskmax,nspecies);
    d_vscale = k_vscale.view_device();
    for (int i = 0; i < ntaskmax; i++)
      tasks[i].vscale = &k_vscale.view_host()(i,0);
  }
}
