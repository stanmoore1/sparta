# Split Kokkos move: prototype notes

Working notes for the prototypes behind `package kokkos move/split`. Delete
this file before any of this is merged.

## Branches

Both are based on `kk_pr683_update4` (PR 683, which has the two-pass move).

| Branch | Adds |
|---|---|
| `claude/exciting-volta-na9bpj` | `move/split` selector, lean first kernels (`hit`, `cell`, `inside/hit`), this directory |
| `claude/exciting-volta-na9bpj-passloop` | the above plus the event move (`event`) |

## The options

`package kokkos move/split <value>`, or `-pk kokkos move/split <value>`:

| Value | First kernel(s) | Deferred to the full kernel | Launches |
|---|---|---|---|
| `no` | none | everything | 1 |
| `inside` | PR 683 straight-line pass | particles that leave their cell, or are in a cell with surfs | 2 |
| `hit` | lean kernel: full cell walk, no collide/react/tally code | particles that hit a surf, or a box face treated as a surf | 2 |
| `cell` | lean kernel, also no line/tri intersection code | particles that reach a cell with surfs | 2 |
| `inside/hit` | straight-line pass, then lean kernel over its list | as `hit` | 3 |
| `event` | lean kernel stops at each surf hit; one collide kernel per surf collide model; repeated `MOVE_EVENT_PASSES` (2) times | particles with more hits than passes, box faces treated as surfs | 4 + 2 per model |
| `auto` | `inside` on GPUs with the PR 683 heuristic, `no` on CPUs | | |

`auto` is the default and is meant to behave exactly as PR 683 does.

## How it is built

All in `src/KOKKOS/update_kokkos.{h,cpp}`.

- **One move kernel, several builds of it.** `moveOne<DIM,SURF,...>` is still
  the only copy of the cell walk. `SURF` is now an enum: `SURF_FULL` is the
  old kernel, `SURF_DEFER_HIT`, `SURF_DEFER_CELL` and `SURF_EVENT` are lean
  builds. The lean builds return before the collision code, so the compiler
  drops the collide models, reactions and tallies from them. There are three
  short blocks in `moveOne` for this; search for `lean kernel`.
- **Deferral is exact.** `defer_move()` saves a particle at the start of an
  advection loop iteration: `icell` and `dtremain` in the particle, `xnew`,
  `pflag` and `exclude` in `d_defer_state`. A separate build of the full
  kernel, `SURF_RESUME`, resumes it and repeats that iteration, so the
  single kernel (`SURF_FULL`) has no resume code. `xnew` is saved, not recomputed,
  so this is also correct with a field.
- **No host waits.** As in PR 683, a kernel that follows a list runs
  `concurrency()` threads, each looping over the device-side count with
  stride `indirect_stride`.
- **Counters.** Each lean kernel reduces into its own result view
  (`d_lean_reduce`, `d_pass_reduce[]`), summed on the host. With atomics for
  the per-cell counters the lean kernel was many times slower than the
  single kernel on 4 OpenMP threads.
- **One dispatch.** The PR 683 two-pass code moved into the same selector in
  `move()` as the new modes, so `inside` can also be forced on CPUs for
  testing. `launch_move()` picks the kernel flavor (serial or reduction).
- **Event move.** At a hit the lean kernel moves the particle to the hit
  point, updates `dtremain`, and appends a `MoveEvent`. The collide kernel
  (`TagUpdateMoveCollide<SC,...>`, model class as template argument, no
  switch) does the collision and tallies, then flags the particle
  `PSURF+1+isurf`. That is the flag a reaction product already carries, so
  the lean kernel resumes it through the existing entry code. Every collide
  kernel loops over the whole event list and skips other models' events:
  this replaces a sort, and needs no host count.

## What was verified (CPU only)

OpenMP build, gcc 13, 1 thread, 4 threads, and 4 MPI ranks.

- Every mode gives **bit-identical stats output** to `no` on: circle,
  circle.transparent, sphere, axi, step, spiky, forcing.2d, chem,
  surf_collide (circle.diffuse, circle.cll, circle.td, beam.td,
  beam.diffuse, beam.impulsive), tally_computes (surf.collision.tally),
  surf_react_adsorb (circle.ps, beam.face.gs).
- Reaction cases (surf_react_adsorb circle.gs_ps, beam.surf.ps,
  tally_computes surf.reaction.tally, surf_react_heatflux) and MPI axi
  can differ between modes
  **only through the order of the migrate list**. The split modes append
  deleted and sent particles in a different order, which changes particle
  order afterwards. With the list sorted before both
  `migrate_particles()` calls in `update_kokkos.cpp` (a two-line
  `std::sort` of `mlist_small`, test only, not committed), `inside`, `hit`,
  `cell` and `inside/hit` are bit-identical on those too (gs_ps and axi
  also with 4 ranks; heatflux was not rerun with the sort). `event` was not rerun with the sort; unsorted it matches `hit`
  exactly on the reaction cases.
- `react/retry yes` with reactions: identical.
- **Not verified: any GPU build.** Nothing here was compiled with CUDA or
  HIP. Not run: the regression suite, `SPARTA_KOKKOS_EXACT` builds.

`compare_split.sh` in this directory reruns these comparisons.

## CPU cost

The single kernel stays the CPU default. Against an unmodified
`kk_pr683_update4` build, the default path executes the same number of
instructions in the move kernel to within 0.4% (valgrind, sphere case), and
`Move` times on sphere, free and collide differ by less than the run-to-run
noise of the test machine (about 5%). Forced on, 1 thread, the lean modes were within about
10% of `no` either way on the examples above (40K-70K particles, 1000
steps, a shared 4-core machine: treat as noise-level). `inside` and
`inside/hit` are much slower on threads when most particles leave their
cell, because every listed particle does an atomic append.

## What to measure on GPUs

1. `launch_latency` here: the cost of one more launch, queued, fenced, with
   a count read back, and of the fixed-thread kernel over an empty list.
2. Per kernel: registers, scratch and occupancy of `SURF_FULL`,
   `SURF_DEFER_HIT`, `SURF_DEFER_CELL`, `SURF_EVENT` builds of `moveOne`.
   This is the claim the whole design rests on and it is untested.
3. Move time for every mode on free, collide, sphere and IXV, MI300A and
   H100, at a small and a large particle count.
4. The deferred fraction (`d_ndefer`, `not_updated_cnt`, `d_nevent`), which
   decides between `hit`, `cell` and `inside/hit`.
5. Whether the AMDGPU miscompile (see `surf_collide_dispatch` in
   `update_kokkos.h`) still needs the `noinline` once the hot kernel has no
   model code. The full kernel still has the multi-exit loop.

## Known gaps

- **Memory.** Lists are sized to the particle count: 36 B per particle for
  the deferred list, plus 32 B for the two event lists in `event` mode.
  They could be sized from the measured fraction, with the single kernel as
  the fallback on overflow.
- **No heuristic for the new modes.** Only `auto`/`inside` has one. A
  particle-count threshold and a deferred-fraction check belong next to the
  existing `MOVE_TWO_PASS_*` logic.
- **Fixed-thread kernels and large lists.** With a large deferred fraction
  each thread loops over many particles. A fenced count and an exact range
  may then be faster; `launch_latency` gives the cost of the fence.
- **`event` collide kernels scan the whole event list**, once per surf
  collide model.
- **`event`: the stuck counter restarts** for a particle deferred by the
  last pass.
- **Compile time.** Each lean build is another instantiation of `moveOne`
  per DIM and REACT; `event` adds a collide kernel per style.
- **GPUs with `SPARTA_KOKKOS_REDUCE_ARCH`** only split when asked to.

## Not prototyped

- **Outline instead of split.** Keep one kernel but move the surface event
  code behind a `noinline` call, extending what `surf_collide_dispatch`
  does on HIP. Zero extra launches; whether it lowers register and scratch
  use depends on the backend's calling convention.
- **Commit-at-end lean kernel.** Work on a local copy of the particle and
  write it back only on completion, so a deferred particle is untouched and
  needs no saved state. Simpler contract, but the copy may cost registers.
- **Kokkos graphs** to replay the fixed kernel sequence.
- **Box-face and migration kernels** of the full pass-loop plan.
