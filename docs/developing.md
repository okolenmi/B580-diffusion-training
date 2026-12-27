# Developing

Rules for changing this repository. They are short on purpose: a rule that can be checked gets followed. Where a script enforces one, it is named.
Layout and flow: `architecture.md`. What exists: `status.md`.

## The three questions before a change

1. Which layer owns this? (table below)
2. Is it a process choice (a node field), an environment fact (a graph setting) or a machine fact (app settings / `.env`)?
3. Is a wire the honest model, or is it an event (going backward: end of epoch, prompts changed, checkpoint due)?

## Where code goes

`python scripts/check_imports.py --list` prints the enforced table; `scripts/check_imports.py` fails the gate on a violation. In short:

| Package | May import | Never |
|---|---|---|
| `background`, `storage` | stdlib; usable by every package, the backend included (`storage.tensors` needs torch, so not the backend) | anything else in the repo |
| `graph`, `families/api`, `families/registry` | stdlib (plus `graph` for the families) | torch, anything else in the repo |
| `diffusion` | torch | anything else in the repo |
| `families/general`, `families/<name>` | `families/api`, `graph`, `diffusion`, torch; a family only itself | other families, nodes, engine, backend |
| `data`, `engine` | `graph`, `families/api`, `families/registry`; `engine` also `data` and `diffusion` | nodes, backend, a concrete family |
| `nodes` | `graph`, `data`, `engine`, `families/api`, `families/registry`, `perf` | a concrete family, backend |
| the labs `perf` ← `accept` ← `lab` | `engine`, `data`, `families`, `diffusion`, `graph`; each also the labs to its left | nodes, backend |
| `backend` | its own layers (`domain` ← `application` ← `infrastructure`, `presentation`; `bootstrap` and `wiring` build the concrete objects and may import all of them; a route reaches an adapter only through a use case); `graph`, `families/api` | torch at import time |
| `frontend` | itself; talks to `/api/v1` | anything Python by name |

Inside a package imports are relative, between packages absolute. ComfyUI is never imported by production code; the two parity scripts in
`accept/` run as separate processes and take our folders off `sys.path` first (also checked).

Where does this logic go? The first yes wins:

1. True only because the model is SDXL or Anima → `families/<name>/`.
2. True of several models but needs torch → `families/general/`; the mathematics of a diffusion process, which sampling needs too → `diffusion/`.
3. The server needs it without torch (listing, detecting, validating) → `families/api` or a `fingerprint.py` beside the family.
4. About running a graph (order, events, completion) → `graph/`, never a node.
5. About drawing or editing a node → catalog metadata (`Group`, `Port`, `MODULES`) plus the generic editor code; never a node-specific branch in the frontend.
6. A step of training a person may want to replace → a node with one clear job; an optional extra of a node → an addon (`internals/addons.md`).
7. A computation every training step needs fast → `engine/`.
8. Anything else is a utility: put it where its only caller lives and promote it when a second caller appears. No `utils.py`.

A file that needs a section-header comment to separate two topics is two files.

## Writing a node

A node declares class data and does its work in `make(self, inp)`; `__init_subclass__` validates the declaration at import, so a broken node fails at
import, not at the first run. The runner calls `build(**given)`, which is final: it turns what the graph holds into `Inputs` (`graph/inputs.py`) and
calls `make`. The smallest node is `nodes/primitive/values.py`:

```python
class _Constant(Node, base=True):        # base=True: shared behaviour, not a node a person can add
    CATEGORY = "Primitive"

    def make(self, inp):
        return {"value": inp.value}

class FloatNode(_Constant):
    DISPLAY_NAME = "Number"
    INPUTS = {"value": Port("value", float, required=False, default=0.0)}
    OUTPUTS = {"value": Port("value", float)}
```

Rules every node follows:

- **Read inputs as `inp.name`.** An optional port that was not given holds its declared `default`, so a node never restates a default (`inp.rank`, not
  `inputs.get("rank") or 16`, which also swallows a valid 0). Required, `multi` (a list) and `choices` are checked before `make` runs. A name the node does
  not declare raises, so a typo fails the first run. Ports that only exist once a dynamic node resolves are read with `inp["name"]` / `inp.as_dict()`.
- **Fail with `raise self.error("...")`**: it names the node (`Sampler: the size must be ...`). No hand-written prefixes. What an engine call refuses
  with its own exception goes through `with self.refusing():` (`refusing(SaveError)` for another type).
- **Report through the node**, never by building a frame: `self.show_status(text)` (the node's own line, with `images=` under it), `self.show(frame)` (its other
  displays), `self.warn(message)`, `self.note(stream, ...)` (a stream every node shares). They name and sign the frame.
- **A text field that holds a list** is read with `storage.text.items(inp.field, float)`: commas or new lines, blanks skipped, the same everywhere.
- **Model-facing nodes derive `EngineNode`** (`nodes/base.py`): `self.device`, `self.family(part.family_id)`, `self.machine.dtype(part.dtype, "precision.vae",
  torch.float16)` and `self.machine.precision(...)` replace the settings lookups each node used to repeat. Addons that need the same use `Machine(context)`.
- **One way to each shared thing**: a VAE is held for a block (`with self.machine.vae(part)`, or `vae_decoder(part)` to make pictures), text encoders come
  from `self.encoder_parts(inp.encoders)`, a denoiser from `borrowed_denoiser` of `nodes/shelf.py`, a dataset from `nodes/datasets` (`dataset_of`, `library_of`,
  `datasets_of`), pictures reach the node's card through `card_pictures` of `nodes/cards.py`. Never load, release or list them by hand.
- **In the server too**: a name a person gives is checked by its `NameRule` (`application/names.py`); "a real number, not `True`" is
  `storage.record.is_number` / `is_int`, in every package. Work that outlives its request is a `Job` in a `Jobs` registry (`application/jobs.py`);
  another kind of saved document gets an `EntryKind` and the look-up / list / delete use cases (`use_cases/library_entries.py`).
- **Families of nodes share a base class** (`base=True`, or abstract): the optimizers (`OptimizerNode.algorithm`), prompt stages (`_StageNode.stage`),
  constants, learning-rate schedules (`ScheduleNode.schedule`), the Trainer's addons (`TrainerPartAddon.part(TrainerSetup)`), the research trainers' loop (`GridTrainingNode.train`). A new member declares
  its ports and one hook.
- **`diagnostics(self, inp)`** (advice while a node is being edited) gets the same `Inputs`, with defaults filled in but nothing refused: the params may be half-typed.
- **`MEMORY_FIELDS`** lists the inputs that change the run's memory peak (the server fingerprints a run by them); a name that is not an input fails at import.
- Keep `make` short: parse, call the engine, return. Work with its own steps (quantizing, picking a store) is a private method of the node or an engine class.

What a node and an addon share (parameters, groups, events, `make`, `error`, the declaration checks) is `graph/element.py`: a port name may not contain `.`, and more than 8 fields need `GROUPS`.
What a node may declare (`graph/node.py`): `INPUTS`/`OUTPUTS`, `POSSIBLE_*` (shape depends on resolve), `GROUPS`, `EVENTS_IN`/`EVENTS_OUT`,
`ADDON_SLOTS`, `MODULES` (what is worth watching), `READS_SETTINGS`, `SETTINGS`, `DYNAMIC`, `CATEGORY`. `resolve(params)` says what the node
will have once files are read (`contracts/resolve.md`); it reads headers only, with a size cap, never the weights.

- A wire's type is the Python class of the handle that travels on it; handles are real objects (`DenoiserPart`, `Conditioning`, ...).
- Ports and names are API: they are saved in graphs. Change them like any contract (below).
- Environment (device, precision, limits, seeds) comes from graph settings; declare them in `READS_SETTINGS`. Never write `"xpu"` or a dtype literal in a node.
- Nothing family-specific in a node: call the family through `families/api`.
- No module-level "current" state; state lives on an object with run lifetime. Graph logic is single-threaded; threads are for I/O and prefetch only.
- Memory: anything that holds more than a few MB on the device is accounted through the engine's residency manager so admission sees it.
  Never call `empty_cache` or `synchronize` from a node; `engine/runtime` owns them.
- Cancel-aware: check `context.should_cancel()` in long loops.
- Adding a family: a `families/<name>/` with `fingerprint.py` (decisive header keys), parts, conditioning, latents, objective, adapters (the module
  groups and their path patterns) and `family.py` (a `ModelFamily` subclass), and its id in `families/registry.py`; cover detection and a toy pipeline
  in `tests/`.

## Errors and logging

- Fail early and name the thing: node uid, port, file, value. A message that cannot be acted on without a debugger is a bug.
- Catch the specific exception, add context, re-raise or turn it into a validation code. No catch-all to continue.
- Tell the person through a node's `diagnostics` or an info display, not `print`.
- No silent fallbacks: an unavailable option fails, or the fallback is chosen visibly.

## Comments and docs

| Put it in | What |
|---|---|
| the name or type | what a thing is |
| a short comment | why a non-obvious choice was made; one to three lines, true now |
| the docstring | the contract a caller must know; no history |
| `docs/decisions/NNNN-*.md` | a decision with a cost and a test that pins it |
| `docs/experiment-results.md` | measured numbers and incidents; code cites the entry, it does not copy it |
| `docs/status.md` | what is built, missing, waiting on hardware |
| git history | how it used to be |

No measurements and no history ("previously", "used to") in code comments; a comment that restates the next line is deleted. If a long
explanation is needed to understand the code, simplify the code. `scripts/check_comments.py` flags numbers with units and history phrases;
`scripts/check_doc_links.py` and `scripts/check_doc_refs.py` fail on dead links, citations and repo paths. Do not delete or rename an
`experiment-results.md` entry a comment cites.

## Tests

- Plain scripts with the `check()` helper of `tests/support.py` (no pytest in the trainer): `python -m tests.<name>`, grouped by what they protect
  (`tests/README.md`); backend suites in `backend/tests/`, frontend in `frontend/tests/` (`node --test`). `python run_tests.py` runs the guard tier (what notices trouble in parts you did not touch),
  `--acceptance` adds the slow whole-system tests, `--all` the scoped tests of single features, `python run_tests.py --all trainer -- <name-part>` one. After a change run the guard tier; run the scoped tests of the feature you are changing; nothing after a docs edit. `tests/tiers.py` lists the tiers: a new test file must be put in one.
  The console is quiet: failures as they happen and a progress line every 20 s; `-v` shows everything. Every suite's output is kept in `.test-logs/<suite>.log` and what failed is repeated at the end; a trainer or browser check that runs
  longer than its limit (900 s / 600 s) is killed and reported with its last output, and the trainer pool says every minute what is still running. A failed script is reported with the checks that failed and the end of its exception.
- Only `tests/check_card.py` uses the card (tiny models; its parts and switches are in its docstring: `engine` and `profile` by default, `graph` and `numerics` when named, `TESTS_CARD=off` skips it, `TESTS_CARD=cpu` tries it on the host). Everything else runs on the host stand-ins, in a pool, because several scripts at once would fight over the card's memory. A check that should also run on the card gets a `device` for `rig` in `check_engine.py` and a part in `check_card.py`, not a second copy of the script.
- Every file's docstring says its purpose. A bug fix gets the test that fails without it. Remove tests that guard nothing.
- Deterministic: seeded, no wall-clock assertions. Fixtures hold no weights; tiny random models are built in the test. Do not mock the layer under test.
- `scripts/check_quality.py` holds ruff (and mypy, when installed) for `backend`, every trainer package but `tests`, `scripts`, `run.py` and `console.py` to `scripts/quality_baseline.json` (the packages are listed once, `PACKAGES` in `scripts/check_imports.py`):
  a count may fall, never rise; re-record with `--update` only for a deliberate reason, named in the commit message.
- Everything must run on CPU. A behaviour that needs the card goes into `TESTING.md` with how to check it, and is marked `untested` in `manual/`.

## Writing lab code

The labs keep results through `perf/output.py` (`write_result` for a Markdown report with its JSON, `write_markdown`, `write_json`: whole files, UTF-8; `read_json` reads one back)
and draw tables with `perf/markdown.py`. A child run is `perf/process.py`: `training_command` builds it, `run_logged` keeps its output, limits its time
and checks its exit code.

## Writing a starter

A starter is a `Starter` (`starters/builder.py`): a dataclass of its choices and a function that writes the graph from it with a `Builder`. The command
line and the app's starter forms read the choices and their defaults from `starter.options`. The model files are loaded by `starters/models.py`
(`sdxl_model`, `anima_model`), which also says where the encoders and the VAE come from. Extra parameters are applied with `Builder.override`.

## Changing a public contract

Port names, handle classes, event types, graph JSON keys, catalog format, setting keys, REST routes and database schemas are in `contracts/`.
Change the contract page first, update every user (`grep`; starters and frontend included) in the same commit, and bump `catalog_format` or the
graph `format` if the editor must tell. Saved graphs are not migrated; that is an owner decision, so a change may invalidate old files.

## Before you commit

1. Which layer owns it, and does `check_imports` pass?
2. Could it have been a setting, an event, an addon or a family method?
3. What do the starters, contracts and frontend need in the same change?
4. What happens on Stop, on failure and on a second run in the same process?
5. Where does its memory show up in admission control?
6. Is `status.md` still true?
