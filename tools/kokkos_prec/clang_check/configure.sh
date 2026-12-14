#!/bin/bash
# configure.sh -- configure a clang KOKKOS (Serial) build of SPARTA that shows
#                 silent fp32/fp64 conversions as warnings
#
# Usage: configure.sh <single|mixed> <build-dir> [extra cmake arguments...]
#
# Runs, from the repository's cmake/ folder, with the MPI compiler wrappers
# pointed at clang (OMPI_CXX/MPICH_CXX=clang++, OMPI_CC/MPICH_CC=clang):
#   cmake -G Ninja -C cmake/presets/kokkos_mpi_only.cmake
#     -D KOKKOS_PREC=<single|mixed> -D Kokkos_ENABLE_SERIAL=ON
#     -D Kokkos_ENABLE_OPENMP=OFF -D PKG_FFT=ON
#     -D CMAKE_CXX_FLAGS="-Wimplicit-float-conversion -Wdouble-promotion"
# Extra arguments are passed last, so they take precedence.  Always pass the
# full set of options when re-configuring an existing build directory.
#
# It then generates the style_*.h headers in <build-dir>/src/include (the
# build normally does that first), so that every KOKKOS TU can be checked
# syntax-only right away, and captures the compile command with mkcmd.sh.
#
# A full build (needed only to run SPARTA) takes 20-30 minutes on 4 cores:
#   (ninja -C <build-dir> -k 0; echo "EXIT=$?") > <build-dir>/build.log 2>&1

source "$(dirname "${BASH_SOURCE[0]}")/kkp-env.sh"
[ $# -ge 2 ] || { sed -n '2,23p' "$0"; exit 1; }
P="$1"; B="$2"; shift 2
case "$P" in single|mixed) ;; *) kkp_die "precision must be single or mixed" ;; esac
kkp_check_repo; kkp_check_clang
command -v ninja > /dev/null || kkp_die "ninja not found"
CC_CLANG="$(dirname "$CXX_CLANG")/clang"

OMPI_CXX="$CXX_CLANG" MPICH_CXX="$CXX_CLANG" OMPI_CC="$CC_CLANG" MPICH_CC="$CC_CLANG" \
cmake -S "$KKP_REPO/cmake" -B "$B" -G Ninja \
  -C "$KKP_REPO/cmake/presets/kokkos_mpi_only.cmake" \
  -D KOKKOS_PREC="$P" -D Kokkos_ENABLE_SERIAL=ON -D Kokkos_ENABLE_OPENMP=OFF \
  -D PKG_FFT=ON \
  -D CMAKE_CXX_FLAGS="-Wimplicit-float-conversion -Wdouble-promotion" "$@" \
  || kkp_die "cmake failed"

# style headers, as the ${TARGET_SPARTA_LIB}_PRE_BUILD target makes them
(cd "$KKP_REPO/src" && sh "$KKP_REPO/cmake/make_style.sh" "$(realpath "$B")/src/include" "$KKP_REPO/src") \
  > /dev/null || kkp_die "make_style.sh failed"
"$KKP_SCRIPTS/mkcmd.sh" "$P" "$B"
