#!/bin/sh
# Checks that need several runs of ph2_run: check.sh <check> <ph2_run> <mpirun ... -n>.  Exit code 1: a fault.
check=$1 program=$2
shift 2
mpirun=$*
fault() { echo "$1"; code=1; }
value() { echo "$1" | sed -n "s/.*\"$2\":\([-0-9.e+]*\).*/\1/p"; }  # line, key
code=0
case $check in
wrong_values)  # an error, not a run with another value; without mpirun, which needs 2 s to report an exit code
  for a in "k ten" "k" "n 2.5" "n 1e10" "nrhs 0" "dense yes" "eps 1e-4x" "eps nan" "equilibrate 2" \
    "precision half" "precision single eps 2e-5"; do
    "$program" n 60 $a > /dev/null 2>&1 && fault "accepted: $a"
  done
  "$program" n 60 k 1e1 dense 1 equilibrate 0 > /dev/null || fault "correct values are not accepted" ;;
every_option)  # changes the bits of x; alpha: ctest entry ph2_run.alpha
  hash() { "$program" case plates n 600 k 5 "$@" | sed -n 's/.*"x_hash":"\([0-9a-f]*\)".*/\1/p'; }
  line=$("$program" case plates n 600 k 5)
  [ "$(value "$line" condition)" != "$(value "$line" min_pivot)" ] || fault "condition is min_pivot"
  [ "$(hash case first)" != "$(hash case ellipsoid)" ] || fault "first is ellipsoid"
  [ "$(value "$("$program" case plates n 600 k 5 lu_factor 5)" entries)" = "$(value "$line" entries)" ] ||
    fault "lu_factor changes the build"
  all=
  for a in "" "distance 0.2" "nrhs 2" "eps 1e-3" "eta 1" "nleaf 30" "gap 0.01" "sample 2" "test_columns 0" \
    "equilibrate 0" "id_factor 5" "lu_factor 5" "guard 0.5" "screen 1" "root_tile 20" "precision single"; do
    x=$(hash $a)
    [ ${#x} = 16 ] || fault "no hash: $a"
    case $all in *$x*) fault "no effect, or that of another option: $a" ;; esac
    all="$all $x"
  done ;;
open_plate)  # has no MFIE: alpha has no effect
  hash() { "$program" case rwg_plate n 4 alpha $1 | sed -n 's/.*"x_hash":"\([0-9a-f]*\)".*/\1/p'; }
  one=$(hash 1)
  [ ${#one} = 16 ] && [ "$(hash 0)" = "$one" ] || fault "alpha changes x" ;;
same_hash|rwg_hash)  # equal bits of x and equal factors for each P and t
  problem="n 1500 k 5 nrhs 2"
  [ $check = same_hash ] || problem="case rwg n 7 k 5"
  hash() {  # P t
    OMP_NUM_THREADS=$2 $mpirun $1 "$program" $problem |
      sed -n 's/.*"x_hash":"\([0-9a-f]\{16\}\)".*"MB_factor":\([0-9.]*\).*/\1 \2/p'
  }
  one=$(hash 1 1)
  [ -n "$one" ] || fault "no hash"
  [ "$(hash 3 1)" = "$one" ] || fault "P = 3: other bits"
  [ "$(hash 2 2)" = "$one" ] || fault "P = 2, t = 2: other bits" ;;
savings)  # P times the largest process: the least saving, equal for P = 1; the matrix data alone: the largest
  for p in 1 3; do
    line=$($mpirun $p "$program" n 6000 k 5)
    awk -v n="$(value "$line" N)" -v p=$p -v data="$(value "$line" MB_peak_sum)" -v h2="$(value "$line" MB_h2)" \
      -v rss="$(value "$line" MB_rss_max)" -v b="$(value "$line" saved_build)" -v f="$(value "$line" saved_factor)" '
      function saved(MB) { return 100 * (1 - MB * 1e6 / (16 * n * n)) }
      BEGIN {
        most = saved(p == 1 ? rss : data) + 0.1
        exit !(f >= saved(p * rss) - 0.1 && f <= most && b > f + 1 && b <= saved(h2))
      }' ||
      fault "P = $p: $line"
  done
  # Many columns: the solve has the largest memory (61 % saved).  It is not in the keys (77 %).
  line=$("$program" n 6000 k 5 nrhs 200)
  awk -v n="$(value "$line" N)" -v rss="$(value "$line" MB_rss_max)" -v f="$(value "$line" saved_factor)" \
    'BEGIN { exit !(f > 100 * (1 - rss * 1e6 / (16 * n * n)) + 10) }' || fault "the solve is in saved_factor: $line" ;;
rwg_savings)  # saved_build - saved_factor: 25 to 30 %; with the memory at the end of the build for its peak: 60 to 63 %
  line=$($mpirun 3 "$program" case rwg n 9 k 5)
  awk -v b="$(value "$line" saved_build)" -v f="$(value "$line" saved_factor)" \
    'BEGIN { exit !(b > f + 5 && b < f + 35) }' || fault "P = 3: $line" ;;
figure)  # docs/fig/blocks.tex: the blocks of ph2_blocks; another CPU can change a rank by 2
  new=$("${program%run}blocks") old=$(cat "$(dirname "$0")/../docs/fig/blocks.tex")
  places() { echo "$1" | sed '/farblk/s/{[0-9]*}$//'; }
  [ "$(places "$new")" = "$(places "$old")" ] || fault "other blocks"
  printf '%s\n' "$new" "$old" | sed -n '/farblk/s/.*{\([0-9]*\)}$/\1/p' |
    awk '{ r[NR] = $1 } END { for (i = 1; i <= NR / 2; i++) if ((r[i] - r[i + NR / 2])^2 > 4) exit 1 }' ||
    fault "other ranks" ;;
model)  # ph2_replay against the counters of ph2_run, and against the times of its own run with P = 1
  replay=${program%run}replay
  agree() {  # key, limits of model / run, line of the model, line of the run
    m=$(value "$4" "$1") r=$(value "$5" "$1")
    awk -v m="$m" -v r="$r" -v a="$2" -v b="$3" 'BEGIN { exit !(r > 0 && m >= a * r && m <= b * r) }'
  }
  counters() {  # P, least msgs_build of the model / run, case
    p=$1 least=$2
    shift 2
    row=$("$replay" "$@" pmax $p | grep "\"model\":1,\"P\":$p,") run=$($mpirun $p "$program" "$@")
    # LU: the model does not know which Grams are below the limit and travel as empty blocks.
    for a in "msgs_build $least 1" "msgs_factor 1 1" "msgs_solve 1 1" "MB_msg_build 1 1" \
      "MB_msg_factor 1 1.05" "MB_msg_solve 0.99 1.01"; do
      agree $a "$row" "$run" || fault "$*, P = $p, ${a%% *}: model $m, run $r"
    done
  }
  counters 2 1 n 2000 k 5
  counters 3 1 n 2000 k 5
  counters 5 1 n 2000 k 5
  counters 3 0.98 case plates n 2000 k 25  # some IDs have 2 rounds; the model sends all their tiles in 1 message
  for i in 1 2 3; do  # a busy machine can stop a run between 2 phases
    model=$("$replay" n 2000 k 5 pmax 1)
    run=$(echo "$model" | sed -n 1p) row=$(echo "$model" | sed -n 2p)
    agree t_build 0.9 1.1 "$row" "$run" && agree t_factor 0.9 1.1 "$row" "$run" &&
      agree t_solve 0.9 1.1 "$row" "$run" && exit $code
  done
  fault "P = 1, 3 runs, time: model $m, run $r" ;;
*) fault "unknown check $check" ;;
esac
exit $code
