# Handoff notes: KOKKOS single and mixed precision

Work branch `claude/intelligent-sagan-dwvbb5`, [PR #45](https://github.com/stanmoore1/sparta/pull/45) (the same notes are posted there as a comment). This file describes the state after the merge of `master`; update it as the work moves on. The PR description has the design and the verification results; this file covers what is left, how to do it, and what was learned along the way. The developer documentation of the precision tools is `tools/kokkos_prec/README.md`.

## State after the merge of `master` (December 2026)

`master` (ee2ff5f7, 121 commits) is merged into this branch. How the conflicts were resolved:
- **Method:** `kk_prec_convert.py` was rerun on the merge base and on `master`, and the converted files were merged with this branch (`git merge-file`), so that only logic conflicts were left to resolve by hand.
- **Seeds:** `master` already seeds every KOKKOS random pool from the input script seed (`kokkos_rand_pool_seed()` in `rand_pool_wrap.h`, mixed with the rank). This branch's `kk_pool_seed()` was dropped, so the seed fix is no longer part of this PR.
- **`react/extra`:** `master` fixed the inversion too; its overflow checks are kept together with this branch's per-cell headroom (`cellcount_react()`).
- **Device fixes from `master` ported to KK precision:**
  - the TCE/QK reaction rewrite in `react_tce_qk_kokkos.h`;
  - the axisymmetric a = 0 self-crossing in `geometry_kokkos.h`;
  - the `axpy3()` fix in the templated `MathExtraKokkos`;
  - the energy disposal with no internal DOF in `collide_vss_kokkos.cpp`.
- **New device code from `master`, converted:**
  - `fix field/forcing/grid/kk` publishes a `KK_ACC_FLOAT` array and evaluates the field in double (`field_float`), since it runs once every Nfreq steps;
  - the grid edge test in `GridKokkos::id_find_child()` uses `KK_POS_FLOAT`;
  - `drand_open()` draws are narrowed like the `drand()` draws they replace, and `kk_prec_convert.py` now narrows `drand_open()` itself.
- **Promotion allowlist:** the new device double arithmetic is intended: rounded vibrational levels (`int(x + 0.5)`), reaction thresholds with the double reaction coefficients, and the CLL `1-drand()` draw. `collide_vss_kokkos.cpp` has 48 fewer promotions in both precisions after `master`'s collision changes.
- **Docs:** ported to `doc/src/Section_accelerate.rst`, `Section_start.rst` and `package.rst`; `make html` and `make spelling` pass.
- **CI:** the `kokkos-precision` job follows `master`'s workflow conventions (change filter, `checkout@v7`, apt and ccache caches).

Verified after the merge, Serial backend:
- `kk_prec_audit.py` (0 problems), the converter is idempotent, `gen_kk_structs.py --check`, and `make check` (style) in `src/`;
- mixed and single: build with no errors, promotions within the allowlist, `KokkosTransformView`, the 18 CI examples vs the gold logs (stats), the conservation and seed test, and the 13 feature tests;
- double: build, `KokkosTransformView`, the CI examples, the conservation and seed test (momentum and energy to ~1e-14), and the feature tests.

## Verification still to repeat after the merge

Build each precision from scratch with:
```
cmake -C cmake/presets/kokkos_mpi_only.cmake -DKOKKOS_PREC=double|mixed|single \
      -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_OPENMP=OFF -DPKG_FFT=ON \
      -DSPARTA_ENABLE_TESTING=ON -DSPARTA_SPA_ARGS="-k on -sf kk" cmake
```
- **Full examples, 1 and 4 ranks**, against a build of `master` itself (double): `ctest -j4 --timeout 2400`, then `compare_logs.py --stats MASTER_BUILD/examples NEW_BUILD/examples --pattern 'log.mpi_*'`.
  - ctest's own pass/fail is meaningless here: it diffs against the gold logs exactly, which reduced precision never matches.
  - Check that no run aborted and that no log has NaN/Inf.
  - `SPARTA_KOKKOS_EXACT` builds reproduce the non-KOKKOS gold logs (CI `mpi-kokkos-exact`).
- **A stats flag is not yet a bug.** The reference is one run, and the in-run standard error understates seed-to-seed variance. Before acting on a flag, run `tools/kokkos_prec/ensemble_test/run_ensembles.py --spa double=... --spa mixed=... --seeds 12 dir/in.NAME`, or compare against the non-KOKKOS spread over seeds.
- **Also not rerun since the merge:** the restart test (`restart_test/run_restart.py`), `conversion_test/`, OpenMP (CI example set with `-k on t 2`), ASan/UBSan with `Kokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON`, the 8-seed ensembles, and CPU timing.

## Open items not related to the merge

- **GPU:** never compiled for CUDA or HIP. This is the production blocker. Run all three precisions on hardware through the example comparison and the conservation test. Things that can only fail there:
  - device lambdas in templates;
  - TransformView paths with separate host and device memory spaces;
  - float atomics;
  - transfer cost.
- **Coverage:** 53% of KOKKOS device lines (gcov, mixed). Device region kernels and the vibmode custom update are not exercised by any input.
- **Residual rounding bias:** about 1e-10 per collision for exact 1:2 mass ratios (N/N2). It is documented in the README and well inside the conservation tolerance.
- **Pre-existing on master, not fixed here:**
  - UBSan `qsort(NULL,0)` at `marching_cubes.cpp:934`;
  - disabled examples: the custom restarts need companion files, jagged.3d needs sdata files, and cylinder is too long.

## Conventions and gotchas

- **Commits:** every commit ends with `Co-Authored-By: Stan Moore <stamoor@sandia.gov>` plus the Claude trailers. No model names in commits or the PR. Push to `claude/intelligent-sagan-dwvbb5`.
- **Error messages:** `-screen none` hides SPARTA's error message. When a run fails, rerun with the screen on.
- **Testing machine:** the cloud container has 4 cores and no GPU. Long suites hit the background-job time limit, so run ctest in halves (`-I 1,124`, `-I 125,247`).
- **CI `mpi` job:** red on `2b2f1313c` only because the GitHub runner was shut down mid-run (every test that finished had passed). Later pushes re-run it.

