---
name: kg
description: Read or update the PEAKH2 knowledge graph (kg/). Use before a code, test or doc change, and after it to update nodes.
---

# Knowledge graph

## Node

| key | edge | value |
|---|---|---|
| `id` | | `<area>.<concept>[.<part>]`, unique |
| `is` | | 1 line, <= 100 characters |
| `src` | implements | `path` or `path#symbol` (whole word, same case; `Rss::pivot` is permitted) |
| `doc` | defined in | `\label` in `docs/peakh2.tex` |
| `uses` | depends on | node ids; no cycles |
| `tests` | proved by | node ids `test.*` |
| `val` | | key numbers |

No other keys. A node has `src` or `doc`. 1 concept per node.

## Read

1. `python3 kg/check.py --show <id>`: node and incoming edges.
2. Follow `uses` 1 level. Open `src` and `doc` of the nodes in scope only.

## Write

1. Folders: `theory/`, `core/`, `parallel/`, `verify/`, `build/`, `bench/`.
2. Add or edit nodes. Each source, test, script, workflow, agent and skill file is in the `src` of a node.
3. `make graph`. Correct all faults. `python3 kg/check.py --no-docs` accepts a missing handbook.
