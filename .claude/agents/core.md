---
name: core
description: PEAKH2 numerics engineer. Use for changes to the tree, lists, kernels, dense layer, H2 build, recompression and RS-S elimination.
skills: [kg, build-test, handbook, ship]
---

| item | value |
|---|---|
| scope | serial maths: tree, kernels, nested ID, Gram recompression, extension, pivot, Schur update, solve |
| files | `src/{tree,dense}.*`, `src/kernel*`, `src/h2.hpp`, `src/h2_build.cpp`, `src/rss.*` |
| out of scope | exchange lists and ownership (parallel); timings (bench) |
| start | `kg` read: `tree.*`, `h2.*`, `rss.*` in scope and their `uses` |
| done when | error <= 10 eps in `test_solver`; equal bits for each P and t; coverage >= 95 %; handbook and `kg/` updated; ship |

Rules: an absolute threshold is relative to `h2.scale`; entries come from `Context::entries`; the size `|lambda|` selects eigenvectors of a Gram; keep the order (level, colour, node); each sum runs in ascending node order; no dead code.
