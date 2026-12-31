#!/bin/bash
# Runs ph2_run on several nodes, checks nodes, transport and results, prints a table.  Lines: reports/nodes.jsonl.
# Start it in the root folder on the first node.  The built folder has the same path on all nodes.  Open MPI 4.1.
#   RUNS="1x16 2x16 4x16" N=128000 K=10 scripts/nodes.sh hosts                    # 1 node name in each line, ssh
#   RUNS="1x16 2x16 4x16" N=128000 K=10 sbatch -N 4 --exclusive scripts/nodes.sh  # Slurm
# RUNS   pairs P x t: processes on all nodes x threads of 1 process; 1 core for each thread
# PER    places of the processes: 1:numa (1 in each NUMA domain), 1:node, 8:node
# NET    network for TCP, for example 10.0.0.0/24.  Without NET, TCP is a fault: the fast network is not in use
# WEAK   1: N is the size for 1 node
# LIMIT  largest residual / eps
# CASE N K EPS REPEAT: as for make bench
set -eo pipefail
CASE=${CASE:-ellipsoid} N=${N:-8000} K=${K:-5} EPS=${EPS:-1e-4} REPEAT=${REPEAT:-3}
PER=${PER:-1:numa} WEAK=${WEAK:-0} LIMIT=${LIMIT:-10}
program=$PWD/build/release/ph2_run out=reports/nodes.jsonl log=reports/nodes.log
stop() { echo "nodes.sh: $*" >&2; exit 1; }

[ -n "$RUNS" ] || stop "no RUNS; example: $(sed -n '4s/^# *//p' "$0")"
[ -x "$program" ] || stop "no $program: make build, then start in the root folder"
if [ -n "$1" ]; then
  nodes=$(grep -cvE '^\s*(#|$)' "$1") || stop "no node in the hosts file $1"
  export OMPI_MCA_orte_keep_fqdn_hostnames=1  # else Open MPI cuts a name at the first dot
else
  nodes=${SLURM_JOB_NUM_NODES:?no hosts file and no Slurm job}
fi
export OMPI_MCA_plm_rsh_agent=${OMPI_MCA_plm_rsh_agent:-ssh -o BatchMode=yes -o ConnectTimeout=10}
[ -z "$NET" ] || export OMPI_MCA_btl_tcp_if_include=$NET OMPI_MCA_oob_tcp_if_include=$NET
mpi=(mpirun ${1:+--hostfile "$1"} ${LD_LIBRARY_PATH:+-x LD_LIBRARY_PATH})
mkdir -p reports

about() {  # this node: name|checksum of the program and its libraries|CPU type
  echo "$(hostname)|$(cat "$1" $(ldd "$1" | grep -o '/[^ ]*') | sha256sum | cut -c1-16)|$(
    LC_ALL=C lscpu | sed -nE 's/^ *(Model name|CPU family|Model): *//p' | paste -sd' ')"
}
state=$("${mpi[@]}" --timeout 60 --map-by ppr:1:node bash -c "$(declare -f about); about '$program'") ||
  stop "a node does not answer: look at the names in the hosts file, ssh without password, Open MPI, firewall"
printf 'node|program|CPU\n%s\n' "$state"
kinds() { cut -d'|' -f"$1" <<< "$state" | sort -u | wc -l; }
[ "$(kinds 1)" = "$nodes" ] || stop "$(kinds 1) different nodes answer, not $nodes"
[ "$(kinds 2)" = 1 ] || stop "the program or a library is not the same on all nodes: copy the build again"
[ "$(kinds 3)" = 1 ] || stop "the CPU types differ: the bits of x can differ"

# Open MPI and UCX write the name of the transport to the log.
"${mpi[@]}" --timeout 60 --map-by ppr:1:node -x OMP_NUM_THREADS=1 -x UCX_LOG_LEVEL=info \
  --mca pml_base_verbose 10 --mca btl_base_verbose 100 --mca mtl_base_verbose 100 "$program" n 2000 > $log 2>&1 ||
  { tail -20 $log; stop "the test run on all nodes fails: $log"; }
transport=$(grep -oE 'selected \w+ best|\w+ btl for send|provider: \S+|tag\([^)]+' $log |
  sed -E 's/^selected |^provider: |^tag\(| best$| btl for send$//g' | sort -u | paste -sd' ')
echo "transport: ${transport:=unknown}"
! grep -q "Did not find interface" $log || stop "a node has no address in $NET, and Open MPI ignores NET: $log"
slow="unknown|tcp|$(ls /sys/class/net | paste -sd'|')"  # libfabric gives the name of the network interface for TCP
if [ "$nodes" -gt 1 ] && [ -z "$NET" ] && grep -qwE "$slow" <<< "$transport"; then
  stop "the messages go over TCP or an unknown path: correct UCX or libfabric, or permit TCP with NET=<address>/<bits>"
fi

[[ $CASE = rwg* ]] && power=0.5 || power=1  # rwg: the number of unknowns grows with n^2
commit=$(git describe --always --dirty 2> /dev/null || echo unknown)
for _ in $(seq "$REPEAT"); do
  for r in $RUNS; do
    # --oversubscribe: Slurm can give 1 slot for each node.  --bind-to core refuses more threads than cores.
    run=("${mpi[@]}" -n "${r%x*}" --map-by "ppr:$PER:PE=${r#*x}" --bind-to core --oversubscribe
      --mca mpi_yield_when_idle 0
      -x OMP_NUM_THREADS="${r#*x}" -x OMP_PLACES=cores -x OMP_PROC_BIND=close -x GOMP_SPINCOUNT=1000)
    used=$("${run[@]}" hostname | sort -u | wc -l)
    n=$(awk "BEGIN { printf \"%.0f\", $N * $used ^ ($WEAK * $power) }")
    "${run[@]}" "$program" case "$CASE" n "$n" k "$K" eps "$EPS" | sed "s/^{/&\"commit\":\"$commit\",\"nodes\":$used,/"
  done
done > $out
python3 scripts/show.py nodes,N,P,t,t_build,t_factor,t_solve,residual,MB_peak_max,MB_msg_factor,x_hash < $out ||
  echo "no table: a value is not a number"

value() { sed -n "s/.*\"$1\":\"*\([^,\"]*\).*/\1/p" $out; }
paste <(value N) <(value x_hash) <(value residual) <(value eps) <(value P) <(value t) |
  awk -v limit="$LIMIT" -v runs=$((REPEAT * $(wc -w <<< "$RUNS"))) '
    !($3 <= limit * $4) { print "P x t = " $5 "x" $6 ": residual " $3 " is above " limit " eps"; bad = 1 }
    $1 in hash && hash[$1] != $2 { print "P x t = " $5 "x" $6 ": other bits of x"; bad = 1 }
    { hash[$1] = $2 }
    END { if (NR != runs) print NR " lines, not " runs; exit bad || NR != runs }' || stop "wrong results: $out"
echo "all runs: residual at most $LIMIT eps, equal x_hash for equal N"
