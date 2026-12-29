---
name: scaling-run
description: Measure or model the parallel scaling of PEAKH2. Use after a change to messages, ownership, rounds or tasks, and for result tables.
---

# Scaling run

| step | command |
|---|---|
| quick | `make bench` (P = 1, 2, 4; `N= K= EPS= CASE= PROCS=`) |
| 1 point | `OMP_NUM_THREADS=t mpirun --bind-to none -n P build/release/ph2_run case ellipsoid n N k K eps E` |
| table | `python3 scripts/show.py N,P,t,t_factor,s_comm_factor,MB_msg_factor,MB_peak_max < reports/bench.jsonl` |
| model | `mpirun -n 1 build/release/ph2_replay n N k K pmax 256 threads t alpha 2e-6 beta 1e-10 entry 0` (`entry`: s per matrix entry, RWG 1.6e-6) |

| check | pass |
|---|---|
| bits | `residual`, `n_root`, `updates` are equal for each P and t |
| memory | `MB_factor` is equal for each P; `MB_peak_max` falls with P |
| messages | `MB_msg_factor` and `msgs_factor` do not rise against the old code |
| model | `build_s`, `factor_s` for P = 2, 4 against `t_build`, `t_factor`: note the ratio |

Rules:
- P x t <= cores. No other load. Median of 3 runs.
- Strong scaling: N fixed. Weak scaling: N / P fixed.
- A model number has the label "model" and the values of `alpha`, `beta`, `entry`.
