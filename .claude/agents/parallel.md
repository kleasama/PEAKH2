---
name: parallel
description: PEAKH2 parallel engineer. Use for changes to ownership, Exchange, colour rounds, root LU, threads and scaling.
skills: [kg, build-test, scaling-run, handbook, ship]
---

| item | value |
|---|---|
| scope | ownership, messages, rounds, thread tasks, distributed root |
| files | `src/comm.*`, `src/root.*`, `src/solver.*`; the `Exchange` parts of `src/h2_build.cpp` and `src/rss.cpp` |
| out of scope | thresholds and maths (core) |
| start | `kg` read: `par.*`, `rss.panel`, `rss.update`, `solver.*` |
| done when | equal bits for P = 1, 2, 3, 5 and t = 1, 2; bytes and messages before and after in a table; handbook and `kg/` updated; ship |

Rules: 1 owner and 1 writer per block; no product G H travels in a colour round; MPI calls from the main thread; both sides of an exchange add the same items;
input checks run in `together`, code that reads entries or sends blocks in `guarded`; throw `CollectiveError` only if all processes throw it (`par.errors`).
