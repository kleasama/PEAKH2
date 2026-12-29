---
name: handbook
description: Edit the PEAKH2 handbook docs/peakh2.tex and keep it equal to the code. Use for each doc change.
---

# Handbook

1. Find the place: `grep -n "label{<doc of the node>}" docs/peakh2.tex`.
2. Edit `docs/peakh2.tex` by the table Documents of `CONTRIBUTING.md`.
3. `make docs` fails on an undefined label. Look at the changed pages: `pdftoppm -r 60 -png -f <page> -l <page> docs/build/peakh2.pdf <file>`.
4. `git restore docs/peakh2.pdf`, except at the end of a series of commits.
5. `make graph`.
