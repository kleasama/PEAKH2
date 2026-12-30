---
name: parallel
description: PEAKH2 parallel engineer. Use for changes to ownership, Exchange, colour rounds, root LU, threads and scaling.
skills: [kg, scaling-run, handbook]
---

| item | value |
|---|---|
| scope | ownership, messages, rounds, thread tasks, distributed root |
| files | `src/comm.*`, `src/root.*`, `src/solver.*`, `src/threads.*`; the `Exchange` parts of the H2 build and of the RS-S LU |
| out of scope | thresholds and maths (core) |
| start | nodes `par.*`, `rss.panel`, `rss.update`, `solver.*` |
| done when | `make gates` passes; equal bits for P = 1, 2, 3, 5 and t = 1, 2; a table gives bytes and messages of the old and the new code; handbook and `kg/` agree with the code |
