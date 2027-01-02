# Contributing to PEAKH2

This file holds all rules of the project. Handbook: `docs/peakh2.tex`; `make docs` builds the PDF. Commands: top of the `Makefile`.

Ask the owner first for a change of the mathematics, a default, the elimination order or the public API.

## Code

`python3 kg/check.py --show <node>` gives the code and the handbook section of a rule.

| item | rule | node |
|---|---|---|
| blocks | each block has 1 owner and 1 writer | `par.owner`, `par.writer` |
| bits | equal bits for any process count P and thread count t: sums in ascending node order (solve: by colour, then by node), no reduction of rounded sums across processes, no order that depends on P or t. Exception: the values of `sampled_residual` and `condition_estimate` | `par.bits` |
| order | the elimination order (level, colour, node) is global and fixed | `rss.order` |
| messages | blocks travel through `Exchange` or `share_*`; both sides of an exchange add the same items. In a colour round only Grams, records and panels travel, never a product G H; between levels and to the root: skeleton blocks | `par.wires` |
| threads | `pfor` over tasks; tasks that wait for others: `pgraph` if they are large, else `pfor_in_order`; a large box runs as tiles whose sizes do not depend on t; BLAS has 1 thread; no lock over an inner `pfor`; MPI calls from the main thread only | `dense.tiles`, `dense.blas_threads` |
| errors | input checks run in `together` (exception on all). Code that reads entries or sends blocks runs in `guarded` (a fault on 1 process ends the MPI job); there, throw `CollectiveError` only if all processes throw it | `par.errors` |
| entries | `build_h2` sets D from the near field; ID, couplings, near blocks and LU see D A D only: read entries through `Context::entries` | `h2.equilibrate` |
| thresholds | an absolute threshold is relative to `h2.scale`; the size `\|lambda\|` selects eigenvectors of a Gram | `h2.scale` |
| precision | blocks, factors and messages in `T`; Grams, the work on a pivot box, kernel entries, D and user vectors in double. Only `gram` makes a Gram; only `in_double` and `rounded` change the precision | `dense.precision` |
| C++ | C++20, namespace `ph2`, lines of at most 120 characters, no warnings with `-Wall -Wextra -Wpedantic`; 1 contract comment for each function that is not trivial; no dead code | |
| Python | `make lint` (rules: `pyproject.toml`) | |

## Tests

| item | rule |
|---|---|
| fix | adds a case that fails on the old code |
| case | fails on a planted fault in its target; compares with a dense or closed-form reference; its tolerance comes from the contract |
| accuracy | error against dense LU at most 10 `eps` in each case of the suites; an EFIE on a fine mesh can be above it (`limit.conditioning`) |
| coverage | at least 95 % of the lines of `src/` |
| gates | never skip, disable or loosen a test or a gate |

## Documents

| item | rule |
|---|---|
| change | code, `docs/peakh2.tex`, `README.md` and `kg/` change in 1 commit: algorithm, defaults, options, source map |
| text | ASD-STE100, British spelling, few words, tables before prose; define each symbol; no history ("now", "new", "today"); cut what the code or a table states |
| facts | each fact has a source in the code; each measured number has a run: N, k, `eps`, P, t, machine |
| labels | chapters, sections, equations, algorithms, tables, figures and propositions have `ch: sec: eq: alg: tab: fig: prop:`. Cite with `\ref` and `\eqref`, in code comments with the label (`eq:schur`), never with a number. A new name of a label changes `kg/` in the same commit |
| PDF | not in the repository: `make docs` builds it |
| graph | 1 concept for each node, facts from code and handbook only; `uses` points down. Schema: top of `kg/check.py` |

## Measurements

P x t at most the number of cores, no other load. 3 runs or more: give the least and the largest value, as `make bench` prints them. A number of the replay model has the label "model".

## Commits and push

1. Work on a local branch from `main`. 1 commit for each step.
2. Message: `<area>: <summary>`; the area is 1 short word, lower case. Body: mechanism and measured effect, at most 5 lines. No co-author lines, no session links.
3. No loss of accuracy: the results have equal bits (`x_hash` of `ph2_run`, old and new program on 1 machine), or the body gives the change of the error.
4. Before each push:

| change | gates |
|---|---|
| all | `make gates` (graph, lint, build, test, coverage) |
| memory or index code | also `make asan` |
| `threads.*`, `Timer`, a parallel loop | also `make tsan` |
| handbook | also `make docs` |

5. Push to `main` as a fast-forward. The CI runs `make ci` only: no RWG kernel, the suites on 1 or 2 cores only, no lint, coverage or PDF. Correct a red CI at once.

Tools of the gates: those of `README.md`, and
`apt install pipx latexmk lmodern poppler-utils texlive-latex-extra texlive-pictures texlive-science`, `pipx install ruff`,
`apt install clang libclang-rt-18-dev libomp-dev` (`make tsan`).
