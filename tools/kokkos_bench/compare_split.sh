#!/bin/bash
# Run one example with each package kokkos move/split value and print the
# Move time and the last stats line of each run, to compare them.
#
# usage: compare_split.sh "<launch command>" <example dir> <input script> [modes]
#   e.g. compare_split.sh "mpirun -np 4 ../../build/src/spa_kokkos_omp -k on t 1 -sf kk" \
#          ../../examples/circle in.circle "no hit event"
#
# The stats columns should agree between modes, exactly or statistically:
# see MOVE_SPLIT_NOTES.md.

if [ $# -lt 3 ]; then
  sed -n '2,10p' "$0"
  exit 1
fi

launch=$1
input=$3
modes=${4:-"no inside hit cell inside/hit event"}
cd "$2" || exit 1

for mode in $modes; do
  log=log.split.${mode//\//_}
  $launch -pk kokkos move/split $mode -in $input -log $log -echo none > /dev/null 2>&1
  move=$(grep "^Move " $log | tail -1 | awk '{print $3}')
  stats=$(awk '/^ *Step CPU/{f=1;next} /^Loop time/{f=0} f{l=$0} END{$2="";print l}' $log)
  printf "%-11s move %-10s | %s\n" $mode "$move" "$stats"
done
