# clang_check: find and remove silent fp32/fp64 conversions

The scripted conversion (`../kk_prec_convert.py`) and gcc's
`-Wdouble-promotion` (`../kk_prec_audit.py --promotions`) see only one
direction of the problem.  clang reports both directions:

    -Wdouble-promotion           (widening, float -> double)
    -Wimplicit-float-conversion  (narrowing, double -> float)

In a single or mixed precision build, an expression such as
`KK_FLOAT v = vrm*norm[0];` with a double operand silently computes in double
(slow on GPUs) and narrows the result.  These scripts find every such spot in
`src/KOKKOS`, and `RECIPE.md` says how to fix it.  They are adapted from the
LAMMPS KOKKOS precision toolkit (`tools/kokkos-precision` in LAMMPS), which
cleaned the LAMMPS KOKKOS package the same way.

| File | Purpose |
|---|---|
| `RECIPE.md` | the rules for fixing a flagged line |
| `configure.sh` | configure a clang KOKKOS Serial build in single or mixed precision with the warning flags, generate the style headers, capture the compile command |
| `mkcmd.sh` | capture the compile command of a configured build (called by `configure.sh`) |
| `chk.sh` | per-TU checker: flagged `src/KOKKOS` locations plus compile errors; empty = clean |
| `warntext.sh` | full clang warning text (types, source line, caret) for one TU |
| `survey.sh` | counts `single mixed errors basename` per TU |
| `hdrorigin.sh` | which including TU(s) produce a header's warnings |
| `vc.sh` | gate for a batch of files: both precisions, plus `kk_prec_convert.py` and `kk_prec_audit.py` |
| `allsurvey.sh` | per-file counts over every KOKKOS TU (the authoritative check) |
| `fullsurvey.sh` | the same from a full ninja build log |
| `kkp-env.sh` | shared settings sourced by the scripts |

All scripts print their usage when run without arguments.  They need
`clang++`, `ninja`, and an MPI compiler wrapper (`mpicxx`), find the checkout
with `git rev-parse --show-toplevel` (override with `KKP_REPO`), and keep
their state in `KKP_WORK` (default `$HOME/.cache/sparta-kk-precision`).

## Usage

    T=tools/kokkos_prec/clang_check
    $T/configure.sh single build-clang-single    # also captures the flags
    $T/configure.sh mixed  build-clang-mixed
    $T/allsurvey.sh                              # every TU, both precisions (about 5 min)
    $T/warntext.sh mixed src/KOKKOS/<TU>.cpp     # what to fix, with types
    # fix the flagged lines following RECIPE.md, then
    $T/vc.sh <files>                             # gate before committing
    $T/allsurvey.sh                              # finally: TOTAL 0 in both precisions

No full build is needed for the checks: the warnings are compile-time
diagnostics, and the checkers compile syntax-only with the captured flags.
Build and run SPARTA (e.g. with `../run_examples.py`, `../compare_logs.py`,
and the conservation test) to verify the numerics after a change.

## Rules of thumb (details in RECIPE.md)

- Change only the lines the checker flags; every cast is a no-op in the
  double build.
- Velocity, energy and collision arithmetic stays KK_FLOAT, positions and
  geometry KK_POS_FLOAT, tallies KK_ACC_FLOAT; cast the odd operand.
- Code that SPARTA keeps in double on purpose (masses, reaction coefficients,
  integer level draws, `// KK_DOUBLE` lines) stays double, with the widening
  made explicit and a `// KK_DOUBLE: <reason>` comment.
- A header warns differently through different TUs; check it through
  several, and trust `allsurvey.sh`.
- Large cleanups were done in the LAMMPS original with parallel agents, one
  per family of files, each gated by `vc.sh` before the main thread
  committed; a regex rewriter was tried there and failed (wrong cast
  directions, nested casts, broken statements).  Each fix needs a type
  decision that depends on declarations elsewhere.
