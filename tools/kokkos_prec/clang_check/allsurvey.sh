#!/bin/bash
# allsurvey.sh -- in-scope warning counts over EVERY SPARTA KOKKOS TU
#
# Usage: allsurvey.sh [-j N] [<out-dir>]
#
# Compiles every src/KOKKOS/*.cpp syntax-only in single and mixed precision
# (flags from mkcmd.sh, N in parallel, default: the number of cores) and
# prints, per precision, the number of distinct flagged locations per
# src/KOKKOS file (headers counted once), a TOTAL line, and the number of
# compile errors.  The per-TU checker output is kept in <out-dir>
# (default $KKP_WORK/allsurvey) as <tu>.<single|mixed>.
#
# This is the authoritative check, the equivalent of the full rebuild of the
# LAMMPS toolkit (fullsurvey.sh --rebuild --touch): the warnings are
# compile-time diagnostics, so compiling every TU syntax-only reports all of
# them, in a few minutes instead of a full build.
#
# Exit status: 0 if no location is flagged and no TU has compile errors in
# either precision, 1 otherwise (usable as a CI check).

source "$(dirname "${BASH_SOURCE[0]}")/kkp-env.sh"
J="$(nproc 2> /dev/null || echo 4)"
[ "${1:-}" = "-j" ] && { J="$2"; shift 2; }
[ "${1:-}" = "-h" ] && { sed -n '2,17p' "$0"; exit 0; }
OUT="${1:-$KKP_WORK/allsurvey}"
kkp_check_repo; kkp_check_clang
mkdir -p "$OUT"; rm -f "$OUT"/*.single "$OUT"/*.mixed
(cd "$KKP_REPO" && ls src/KOKKOS/*.cpp) | xargs -P "$J" -I{} bash -c \
  'b=$(basename {} .cpp); for p in single mixed; do "$0/chk.sh" $p {} > "$1/$b.$p" 2>&1; done' \
  "$KKP_SCRIPTS" "$OUT"
status=0
for p in single mixed; do
  echo "== $p"
  cat "$OUT"/*."$p" | grep -E '^src/' | sort -u | cut -d: -f1 | sed 's#src/KOKKOS/##' \
    | sort | uniq -c | sort -k1,1nr -k2,2
  nloc=$(cat "$OUT"/*."$p" | grep -E '^src/' | sort -u | grep -c .)
  nerr=$(cat "$OUT"/*."$p" | grep -c '^ERROR')
  echo "TOTAL $nloc locations; $nerr error lines ($p)"
  [ "$nloc" -eq 0 ] && [ "$nerr" -eq 0 ] || status=1
done
exit $status
