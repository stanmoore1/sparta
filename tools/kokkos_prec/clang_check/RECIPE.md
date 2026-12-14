# Recipe: remove silent fp32/fp64 conversions in a SPARTA KOKKOS file

Goal: no `-Wimplicit-float-conversion` and no `-Wdouble-promotion` warning
(clang) in the KOKKOS package, in BOTH the single and the mixed precision
build.  Make each conversion explicit, or keep the math in its intended
precision.  Every change must be a no-op in the default double build.

This is the recipe of the LAMMPS KOKKOS precision toolkit
(`tools/kokkos-precision/RECIPE.md` in LAMMPS), adapted to SPARTA's three
precision types and to SPARTA's own conversion tools.

## Checker (a file is done when it prints NOTHING in both precisions)

Run from the SPARTA checkout, with `T=tools/kokkos_prec/clang_check` and the
compile commands captured by `configure.sh` (see README.md):

    $T/chk.sh single src/KOKKOS/<TU>.cpp [<header>.h]
    $T/chk.sh mixed  src/KOKKOS/<TU>.cpp [<header>.h]
    $T/warntext.sh single src/KOKKOS/<TU>.cpp [<header>.h|.]   # types, source, caret
    $T/vc.sh <file> ...                                       # gate: both precisions + SPARTA checks

`chk.sh` prints every flagged `src/KOKKOS/<file>:line:col` the TU reaches
(the `.cpp` and its headers) plus `ERROR:` lines.  A file with ERROR lines is
never clean.  A header is checked through the TUs that include it.

## Types

| typedef | double build | mixed | single | used for |
|---|---|---|---|---|
| `KK_FLOAT` | double | float | float | velocities, rot/vib energies, temperatures, collision, reaction and surface collision arithmetic |
| `KK_POS_FLOAT` | double | double | float | positions `x[]`, `dtremain`, grid cell `lo/hi`, surface element coordinates and normals, the move and geometry kernels |
| `KK_ACC_FLOAT` | double | double | double | per-grid/per-surf tallies, accumulations, per-cell statistics |

`KK_ACC_FLOAT` is double in single AND mixed (in LAMMPS it is float in
single), so accumulator casts matter in both builds.  `KK_POS_FLOAT` differs
from `KK_FLOAT` only in mixed: many mixed-only warnings are a velocity meeting
a normal or a position.  Views: `t_kkfloat_*` hold KK_FLOAT, `t_kkpos_*`
KK_POS_FLOAT, `t_kkacc_*` KK_ACC_FLOAT; through atomic and scatter views
clang may name the target type as plain `double`: the declared view decides.

## Rules (change ONLY lines the checker flags)

1. **Math functions.**  Use `Kokkos::sqrt`, `Kokkos::exp`, ... (float
   overloads) on KK_FLOAT operands.  `Kokkos::pow(x, 2)` with an int
   exponent computes in double: write `Kokkos::pow(x, static_cast<KK_FLOAT>(2))`.
2. **Literals and double constants** mixed with KK_FLOAT promote: wrap them,
   `static_cast<KK_FLOAT>(0.5)*v[k]` (constant sub-expressions fold at
   compile time).  A literal takes the type of what it multiplies.
3. **Host double members** used in kernels (base-class members such as
   `tsurf`, `acc`, `vx`, `wx`, `px`, `boltz`, `temp_thermal`, `fnum`): a
   local copy near the top of the device function,
   `const KK_FLOAT tsurf_kk = static_cast<KK_FLOAT>(tsurf);` (a position such
   as `px` gets `KK_POS_FLOAT`), or an inline cast for a single use.  First
   check the Kokkos header: some members already have KK-precision versions
   (`kk_field`, a `KK_FLOAT boltz` member).
4. **Precision follows the purpose of the arithmetic.**
   - Velocity, energy, temperature, probability, collision, reaction and
     surface collision arithmetic: KK_FLOAT.  A KK_POS_FLOAT operand read
     into it is narrowed: `vperp*static_cast<KK_FLOAT>(norm[0])`.  A position
     DIFFERENCE used in velocity math is formed in position precision and
     narrowed once: `wy_kk*static_cast<KK_FLOAT>(x[2]-pz_kk)`.
   - Move, geometry, crossings, `dtremain`, positions: KK_POS_FLOAT.  A
     velocity read into it widens: `static_cast<KK_POS_FLOAT>(v[0])*dt`.
   - Tallies and accumulators (`t_kkacc_*` views, ScatterView/atomic `+=`,
     KK_ACC_FLOAT locals): widen the finished KK_FLOAT product once,
     `d_tally(i,k) += static_cast<KK_ACC_FLOAT>(mass_kk*v[0]);`.  Do not cast
     a literal to KK_ACC_FLOAT while the other operand stays KK_FLOAT.  An
     accumulator value read back into KK_FLOAT math is narrowed explicitly.
   - `MathExtraKokkos::*` helpers are templates whose result type follows
     their arguments (`dot3(KK_FLOAT*, KK_POS_FLOAT*)` returns the wider
     type): cast the RESULT at the boundary; do not change the helper.
5. **Host reductions** into `double` (`double &` reduction arguments, `s_*`
   reduction structs, `MPI_DOUBLE`, base-class `double` results):
   `static_cast<double>(...)`.
6. **Deliberately double code stays double; make it explicit.**  SPARTA keeps
   some arithmetic in double on purpose.  Do NOT move it to float: make each
   widening explicit with `static_cast<double>(...)` and narrow the final
   result once at the KK_FLOAT boundary.  Deliberately double is:
   - lines marked `// KK_DOUBLE: <reason>`, and the local typedefs
     `axi_float` (geometry_kokkos.h), `field_float`, `tce_float`;
   - species masses (`d_species[i].mass`) and expressions with them, reaction
     coefficients `r->d_coeff[k]`;
   - anything converted to an integer (`static_cast<int>(...)`,
     `int x = ...`, `int(x + 0.5)`): a level or index draw;
   - random draws that select an index or a level, compare against a
     cumulative distribution, or appear as `1 - drand()` (can round to 1 or
     0 in float).
7. **RNG.**  `drand()`, `normal()`, `drand_open()` return double: narrow a
   draw that feeds KK_FLOAT math once, `static_cast<KK_FLOAT>(rand_gen.drand())`,
   except in the deliberately double cases of rule 6.
8. **Communication and output buffers are double**: pack with
   `static_cast<double>(...)`, unpack with `static_cast<KK_FLOAT>(...)` (or
   the type of the destination view).

## SPARTA's own conversion tools must agree

`tools/kokkos_prec/kk_prec_convert.py` (the scripted conversion) must stay a
no-op, and `tools/kokkos_prec/kk_prec_audit.py` must report 0 problems, on
every edited file.  `vc.sh` runs both.  Their conventions:

- EVERY line of device code that contains the word `double` (including a
  `static_cast<double>(...)` you add) ends with `// KK_DOUBLE: <short reason>`;
  for a statement over several lines, each line containing `double` needs it.
- In a deliberately double expression write literals as
  `static_cast<double>(2.0)`.  The converter leaves a literal inside any
  `static_cast` alone, but re-narrows a bare `2.0`, or one in
  `static_cast<KK_FLOAT>(...)`, to the class it guesses for the statement.
- If the converter would still change a line, read its diff
  (`python3 tools/kokkos_prec/kk_prec_convert.py <file>`) and adjust the edit
  so that clang and the converter agree.  Never run it with `--apply` for
  this work, and never edit `tools/kokkos_prec`.

## Discipline

- Change ONLY flagged lines.  The one exception is a NEW helper line a
  flagged fix needs (a `_kk` copy, a file-scope `constexpr` constant); list
  every added line in the report.
- Do not retype existing declarations, change function signatures, member
  types, or shared interfaces: report such a change as a proposal.
- Re-check after each group of edits (about 30-40 lines in a large file):
  the count must drop and no new warning or ERROR line may appear.
- Never empty or rewrite an expression wholesale; edit by line number, not
  with a global replace (textually identical lines may need different fixes).
- Preserve formatting and comments; keep lines within about 100 columns.
- Call out anything that is not bit-identical in single or mixed (e.g. a sqrt
  that moved from double to float, a product formed in float instead of
  double).
- Report, do not fix, latent bugs found in passing.

## Reference: the exemplar

`src/KOKKOS/surf_collide_diffuse_kokkos.h` (39 single / 84 mixed flagged
locations to 0/0): `_kk` copies of `tsurf`, `acc`, `wx..wz`, `px..pz` and
`boltz`; KK_POS_FLOAT normals narrowed in velocity math; the mass expression
kept in double; integer level draws kept in double with KK_DOUBLE comments.
