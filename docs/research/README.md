# Research route

Where ideas that are not proven live, so that the product's node list and docs stay about things that work. Everything here is a hypothesis until
an entry says it was measured.

## How it works

1. **An idea goes into [`ideas.md`](ideas.md)** the day it comes up, in a few lines: what it is, why it might matter, what would decide it. No build needed.
2. **An idea worth testing gets its own page** here (`hex-grid.md` is the model): what is known and from where, the plan in stages ordered by information
   per cost, what each stage measures and against what, what would stop the line. A stage is written down before it is built.
3. **Code** goes in `research/` (nothing in the product imports it) and, when it needs the graph, in nodes marked `RESEARCH = True`. Such a node is
   offered in the node list, and accepted by validation, only in a graph whose **Research mode** is on (graph settings, `graph.research`).
4. **A result goes into the idea's page** with the date, what was compared with what, the numbers, and what was not checked; then the idea's row in
   `ideas.md` changes status. A line that failed stays, with why: a negative result is what stops it being tried again.
5. **A proven part moves out**: the node loses `RESEARCH`, its docs move to `manual/` or `internals/`, and `status.md` lists it.

Statuses in `ideas.md`: `idea` (written down), `planned` (has a page), `building`, `measured` (a result is on its page), `adopted`, `dropped`.

## Older research notes

- [`../research-2026-11.md`](../research-2026-11.md): methods read for diffusion fine-tuning (also in the Claude project as the October notes).
- [`../experiments-to-run.md`](../experiments-to-run.md) and [`../experiment-results.md`](../experiment-results.md): the lab's test plan and what it measured.
