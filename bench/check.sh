#!/bin/sh
# Checks that need several runs of ph2_run: check.sh <check> <ph2_run> <mpirun ... -n>.  Exit code 1: a fault.
check=$1 program=$2
shift 2
fault() { echo "$1"; code=1; }
code=0
case $check in
wrong_values)  # an error, not a run with another value; without mpirun, which needs 2 s to report an exit code
  for a in "k ten" "k" "n 2.5" "n 1e10" "nrhs 0" "dense yes" "eps 1e-4x" "eps nan" "equilibrate 2"; do
    "$program" n 60 $a > /dev/null 2>&1 && fault "accepted: $a"
  done
  "$program" n 60 k 1e1 dense 1 equilibrate 0 > /dev/null || fault "correct values are not accepted" ;;
every_option)  # changes the bits of x; alpha: ctest entry ph2_run.alpha
  hash() { "$program" case plates n 600 k 5 "$@" | sed -n 's/.*"x_hash":"\([0-9a-f]*\)".*/\1/p'; }
  default=$(hash)
  [ ${#default} = 16 ] || fault "no hash"
  for a in "distance 0.2" "nrhs 2" "eps 1e-3" "eta 1" "nleaf 30" "gap 0.01" "sample 2" "check 0" "equilibrate 0" \
    "id 5" "guard 0.5" "screen 1" "root 20"; do
    x=$(hash $a)
    [ ${#x} = 16 ] && [ "$x" != "$default" ] || fault "no effect: $a"
  done ;;
same_hash)  # equal bits of x for each P and t
  hash() {  # P t
    OMP_NUM_THREADS=$2 $mpirun $1 "$program" n 1500 k 5 nrhs 2 | sed -n 's/.*"x_hash":"\([0-9a-f]*\)".*/\1/p'
  }
  mpirun=$*
  one=$(hash 1 1)
  [ ${#one} = 16 ] || fault "no hash"
  [ "$(hash 3 1)" = "$one" ] || fault "P = 3: other bits"
  [ "$(hash 2 2)" = "$one" ] || fault "P = 2, t = 2: other bits" ;;
*) fault "unknown check $check" ;;
esac
exit $code
