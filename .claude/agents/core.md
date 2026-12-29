---
name: core
description: PEAKH2 numerics engineer. Use for changes to the tree, lists, kernels, dense layer, H2 build, recompression and RS-S elimination.
skills: [kg, handbook]
---

| item | value |
|---|---|
| scope | serial maths: tree, kernels, nested ID, Gram recompression, extension, pivot, Schur update, solve |
| files | all of `src/` that is not in the list of the agent parallel |
| out of scope | exchange lists and ownership (parallel) |
| start | nodes `tree.*`, `h2.*`, `rss.*` in scope and their `uses` |
| done when | `make gates` passes: accuracy, equal bits, coverage; handbook and `kg/` agree with the code |
