#!/bin/bash
# vc.sh -- verify gate for a finished batch of SPARTA KOKKOS files
#
# Usage: vc.sh [--tus N] file1 [file2 ...]
#
# For each file, compiles it syntax-only in BOTH the mixed and the single
# precision configuration (flags from mkcmd.sh) and counts the in-scope
# warnings attributed to that file and the compile errors:
#   <file>: mixed(w=N e=N) single(w=N e=N)
# Then it runs SPARTA's own checks on the files:
#   kk_prec_convert.py (must not change them) and kk_prec_audit.py (0 problems).
# The batch passes (exit 0) only if every count is zero and both checks pass.
#
# Headers are compiled through SEVERAL including TUs, because a header warns
# differently in different TUs (template instantiation):
#   header.h@tu1.cpp,tu2.cpp   check through exactly these TUs
#   header.h                   check through the first N src/KOKKOS/*.cpp files
#                              that include it (N = --tus or KKP_HDR_TUS,
#                              default 3; if no .cpp includes it directly, the
#                              TUs including a header that includes it are used)
# hdrorigin.sh finds the TUs that produce a header's warnings.  The final
# allsurvey.sh over every TU remains authoritative.
#
# Unlike the LAMMPS toolkit this script never commits: commit the batch
# yourself, following the SPARTA commit conventions.

source "$(dirname "${BASH_SOURCE[0]}")/kkp-env.sh"
NTUS="${KKP_HDR_TUS:-3}"
while [ $# -gt 0 ]; do
  case "$1" in
    --tus)    [ $# -ge 2 ] || kkp_die "--tus needs a number"; NTUS="$2"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    --*) kkp_die "unknown option $1" ;;
    *) break ;;
  esac
done
[ $# -ge 1 ] || { sed -n '2,25p' "$0"; exit 1; }
kkp_check_repo; kkp_check_clang

count() {  # count <diagnostics> <repo-relative file>
  local w e
  w=$(echo "$1" | grep -E "${2}:[0-9]+:[0-9]+: warning:.*\[-(${KKP_WFLAGS})\]" \
        | grep -oE "${2}:[0-9]+:[0-9]+" | sort -u | grep -c .)
  e=$(echo "$1" | grep -E "error:" | grep -vc "\.o\.d'")
  echo "w=$w e=$e"
}

including_tus() {
  local b="$1" n="$2" tus
  tus="$(cd "$KKP_REPO" && grep -lE "#include +\"$b\"" src/KOKKOS/*.cpp 2> /dev/null)"
  if [ -z "$tus" ]; then
    local h
    for h in $(cd "$KKP_REPO" && grep -lE "#include +\"$b\"" src/KOKKOS/*.h 2> /dev/null); do
      tus+="$(cd "$KKP_REPO" && grep -lE "#include +\"$(basename "$h")\"" src/KOKKOS/*.cpp 2> /dev/null)"$'\n'
    done
  fi
  echo "$tus" | grep . | sort -u | head -n "$n"
}

ok=1; files=()
for arg in "$@"; do
  f="${arg%%@*}"; tulist=""
  [ "$f" != "$arg" ] && tulist="$(echo "${arg#*@}" | tr ',' ' ')"
  rel="$(kkp_relpath "$f")" || exit 1
  files+=("$rel")
  if [ -z "$tulist" ]; then
    case "$rel" in
      *.cpp) tulist="$rel" ;;
      *.h)
        tulist="$(including_tus "$(basename "$rel")" "$NTUS" | tr '\n' ' ')"
        [ -n "${tulist// /}" ] || { echo "  $rel: no including src/KOKKOS/*.cpp found; use $(basename "$rel")@<tu.cpp>"; ok=0; continue; }
        ;;
      *) echo "  $rel: not a .cpp or .h file"; ok=0; continue ;;
    esac
  fi
  for tu in $tulist; do
    tu="$(kkp_relpath "$tu")" || exit 1
    mo="$(kkp_compile mixed "$tu")" || exit 1
    so="$(kkp_compile single "$tu")" || exit 1
    mr="$(count "$mo" "$rel")"; sr="$(count "$so" "$rel")"
    via=""; [ "$tu" != "$rel" ] && via=" (via $(basename "$tu"))"
    echo "  $(basename "$rel")$via: mixed($mr) single($sr)"
    { [ "$mr" = "w=0 e=0" ] && [ "$sr" = "w=0 e=0" ]; } || ok=0
  done
done

TP="$KKP_REPO/tools/kokkos_prec"
conv="$(cd "$KKP_REPO" && python3 "$TP/kk_prec_convert.py" --quiet --report /dev/null "${files[@]}" 2>&1)"
echo "  $conv"
echo "$conv" | grep -q " 0 files would change" || ok=0
aud="$(cd "$KKP_REPO" && python3 "$TP/kk_prec_audit.py" "${files[@]}" 2>&1 | tail -1)"
echo "  $aud"
echo "$aud" | grep -q " 0 problems" || ok=0

if [ $ok -ne 1 ]; then echo "  FAILED"; exit 1; fi
echo "  CLEAN"; exit 0
