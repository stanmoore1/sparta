#!/bin/bash
# mkcmd.sh -- capture the compile command of a configured SPARTA KOKKOS build
#
# Usage: mkcmd.sh <single|mixed|double> <build-dir>
#
# Writes $KKP_WORK/full_cmd_<prec>.txt with the complete compile command that
# ninja uses for src/KOKKOS/update_kokkos.cpp in <build-dir> (configured with
# configure.sh).  The MPI wrapper (mpicxx) is replaced by $CXX_CLANG plus the
# wrapper's include flags.  chk.sh, survey.sh, warntext.sh and vc.sh strip the
# source, output, and dependency options and reuse the flags (defines,
# include paths, warning flags) for any other KOKKOS TU.
#
# Re-run it after re-configuring the build.  The build must be configured
# from the same checkout you are editing, or the checkers compile against the
# wrong headers.

source "$(dirname "${BASH_SOURCE[0]}")/kkp-env.sh"
[ $# -eq 2 ] || { sed -n '2,15p' "$0"; exit 1; }
P="$1"; B="$2"
case "$P" in
  single) DEF=SPARTA_KOKKOS_SINGLE_SINGLE ;;
  mixed)  DEF=SPARTA_KOKKOS_SINGLE_DOUBLE ;;
  double) DEF=SPARTA_KOKKOS_DOUBLE_DOUBLE ;;
  *) kkp_die "precision must be single, mixed, or double" ;;
esac
[ -f "$B/build.ninja" ] || kkp_die "$B is not a configured Ninja build directory"
command -v ninja > /dev/null || kkp_die "ninja not found"
kkp_check_clang

OBJ="$(ninja -C "$B" -t targets all 2> /dev/null | grep -oE '^[^:]*src/KOKKOS/[^:]*update_kokkos\.cpp\.o' | head -1)"
[ -n "$OBJ" ] || kkp_die "no object for src/KOKKOS/update_kokkos.cpp in $B (is PKG_KOKKOS on?)"
mkdir -p "$KKP_WORK"
OUTF="$KKP_WORK/full_cmd_$P.txt"
CMD="$(ninja -C "$B" -t commands "$OBJ" 2> /dev/null | tail -1)"
COMP="${CMD%% *}"
case "$(basename "$COMP")" in
  *clang++*) ;;
  mpicxx|mpic++|mpiCC|CC)
    # replace the MPI wrapper by clang++ and the wrapper's compile flags
    MPIFLAGS="$("$COMP" --showme:compile 2> /dev/null || "$COMP" -compile_info 2> /dev/null \
                 | tr ' ' '\n' | grep -E '^-(I|D)' | tr '\n' ' ')"
    CMD="$CXX_CLANG $MPIFLAGS ${CMD#* }" ;;
  *) echo "WARNING: $B compiles with $COMP, not clang++" 1>&2 ;;
esac
echo "$CMD" > "$OUTF"

grep -q -- "-D$DEF" "$OUTF" || echo "WARNING: $OUTF does not define $DEF; check KOKKOS_PREC of $B" 1>&2
for w in -Wimplicit-float-conversion -Wdouble-promotion; do
  grep -q -- "$w" "$OUTF" || echo "WARNING: $OUTF lacks $w; configure with configure.sh" 1>&2
done
home="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "$B/CMakeCache.txt" 2> /dev/null)"
if [ -n "$KKP_REPO" ] && [ -n "$home" ] && [ "$(realpath "$home")" != "$(realpath "$KKP_REPO/cmake")" ]; then
  echo "WARNING: $B was configured from $home, not from $KKP_REPO/cmake" 1>&2
fi
echo "wrote $OUTF ($(wc -c < "$OUTF") bytes, $P)"
