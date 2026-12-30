#!/bin/sh
# Checks that need several runs of ph2_run: check.sh <check> <ph2_run>.  Exit code 1: a fault.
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
*) fault "unknown check $check" ;;
esac
exit $code
