# Decision records

Short records of decisions that a future reader would otherwise have to
re-derive, or -- worse -- would assume away.

Each one is four things and no more:

* **Context** -- what forced a choice.
* **Decision** -- what was chosen.
* **Consequences** -- what that costs, stated plainly.
* **What pins it** -- the test that fails if the decision is quietly
  reversed. A decision with no test is a comment that will be edited.

Written because the alternative was the same reasoning scattered across
code comments, where the *why* is separated from the *what* by whatever
distance the reader happens to look.

## Index

| # | Decision | Cost accepted |
|---|---|---|
| [0001](0001-no-authentication.md) | No authentication; Host/Origin guard instead | No protection against a non-browser client on the network |
| [0002](0002-graph-training-in-process.md) | Graph training runs in the API process (**superseded by 0008**) | A device fault takes the server with it |
| [0003](0003-adopt-surviving-trainers.md) | Adopting trainers that outlived a restart | The supervisor watches a pid it did not spawn |
| [0004](0004-b580-only.md) | Intel Arc B580 only; `xpu` hardcoded | Nothing runs on another accelerator |
| [0005](0005-memory-admission.md) | Memory admission and a per-graph memory budget | A run is refused when the ledger says it does not fit |
| [0006](0006-lora-defaults.md) | LoRA training defaults for new runs | Saved runs keep their stored values |
| [0007](0007-installer-as-browser-surface.md) | First-run installer is a browser surface, not a shell gate (partly withdrawn) | No preflight before start; a missing package surfaces in the UI instead |
| [0008](0008-graph-run-in-a-child-process.md) | Every graph run is a child process; one may stay on afterwards | A model-holding process outlives its run for a while |

Links and repo paths these documents name are checked by
`scripts/check_doc_links.py` and `scripts/check_doc_refs.py`.