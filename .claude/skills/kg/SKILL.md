---
name: kg
description: Read or update the PEAKH2 knowledge graph (kg/). Use before a code, test or doc change, and after it to update nodes.
---

# Knowledge graph

Read:

1. `python3 kg/check.py --show <id>` prints the node and the edges that point to it.
2. Follow `uses` 1 level. Open `src` and `doc` of the nodes in scope only.

Write:

1. Schema of a node: top of `kg/check.py`. Folders: `theory/`, `core/`, `parallel/`, `verify/` (tests), `bench/`.
2. Each file in `src/`, `tests/`, `bench/` and `examples/` is in the `src` of a node.
3. After a change: correct the text of each node whose `src` you changed. The check finds a wrong name, not a wrong text.
4. `make graph`.
