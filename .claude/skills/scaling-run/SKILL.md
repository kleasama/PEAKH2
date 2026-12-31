---
name: scaling-run
description: Measure or model the parallel scaling of PEAKH2. Use after a change to messages, ownership, rounds or tasks, and for result tables.
---

# Scaling run

| step | command |
|---|---|
| all points and the model | `make bench` (`CASE= N= K= EPS= REPEAT=`, `RUNS="1x1 2x2"`: pairs P x t) |
| several nodes | `RUNS="1x16 2x16" scripts/nodes.sh hosts`; Slurm: no hosts file; TCP: `NET=10.0.0.0/24` |
| 1 point | `OMP_NUM_THREADS=t mpirun --bind-to none -n P build/release/ph2_run case ellipsoid n N k K eps E` |
| table | `python3 scripts/show.py N,P,t,t_factor,s_comm_factor,MB_msg_factor,MB_peak_max < reports/bench.jsonl`; model: `reports/replay.jsonl` |
| model for more processes | `mpirun -n 1 build/release/ph2_replay case ellipsoid n N k K pmax 256 threads t` (all options: `ph2_replay help`) |

| check | pass |
|---|---|
| bits | `x_hash` is equal for each P and t, and for the old program |
| memory | `MB_factor` is equal for each P; `MB_peak_max` falls with P |
| messages | `MB_msg_factor` and `msgs_factor` do not rise against the old code |
| model | `t_build`, `t_factor` of the lines with `model` 1 against those of the run at the same P x t: note the ratio |

As root: the exports of `CLAUDE.md`. Strong scaling: N fixed. Weak scaling: N / P fixed. Next to a model number: the values of `alpha`, `beta`, `entry`.
