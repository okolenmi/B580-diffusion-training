# Generation

Text to image for SDXL and Anima. The sampler, tiling and recipe store live in `engine/generate`; the nodes in `nodes/generate`; the lab uses the
engine parts from there. Starters: `sdxl-image` and `anima-image`.

## Nodes

| Node | Does |
|---|---|
| Encode Prompt | text to a conditioning handle through the family |
| Sampling Settings | steps, guidance, sampler, size, first seed: one value for every node that draws |
| Sampler | the denoising loop with those settings (`sampling` wire, `batch`); holds the denoiser on the card between runs (below) |
| Decode Image | VAE decode, tiled when the picture does not fit |
| Save Image | PNGs with the recipe stored inside |
| Preview Image | shows pictures in an `image` view, served from `/api/v1/artifacts` (`contracts/apps.md`) |
| Adapter Stack | a list of LoRA files, baked in when the Sampler loads the denoiser (below) |

## Sampler

The scheme is the family's `generation` (`engine/generate/scheme.py`).

- **SDXL:** Euler and DPM++ 2M; `normal`, `simple`, `karras`; guidance and epsilon scaling.
- **Anima:** rectified flow, Euler on the shifted flow line with the family's shift; `simple` and `normal`; guidance; sizes in multiples of 16.
  DPM++ 2M and Karras are not defined for flow and are refused.

The flow sampler's maths is unit-tested (exact recovery with a network that knows the clean sample); its agreement with ComfyUI's Anima output
is not checked.

### Denoiser shelf

The Sampler keeps its denoiser on the card (`engine/generate/shelf.py`): it moves to the host only when the VRAM budget needs the room. This is
what the standby worker keeps alive between runs (`standby-worker.md`).

## Live preview

An addon of the Sampler, on by default (`nodes/generate/live_preview.py`, `engine/generate/preview.py`). Every N steps it turns the
clean-image estimate of the first picture into a small JPEG and sends it to the Preview Image downstream, whose card then shows the finished
image in place of it.

- `latent2rgb` reads colours off the latents with the family's projection (SDXL, Anima): no model and no memory.
- `vae` decodes shrunk latents with a VAE loaded only while sampling.
- Nothing is computed when no Preview Image is downstream. Any failure only stops previews for the run, with a warning.

## Pictures while training

Training Samples draws the same prompts and seeds with the model that trains, to see the progress side by side.
It hears the trainer's events by scope, like Save Adapter, so it needs no event wires: `RunStarted` (once, after the preparation and before the first step: the start column,
`baseline`) and `StepFinished` (every `every` steps and the last one). Wired in: the trainer's `session` (the same wire Save Adapter takes, `internals/model-stages.md`), the VAE, one Encode Prompt per prompt and a Sampling Settings node;
each prompt is drawn with `seeds` seeds, at the size and with the sampler the settings give (the starters use the training resolution).

- The adapter is at full strength everywhere (the timestep gate is overridden), as a saved file applies it. The denoiser is switched to `eval` and back, under `no_grad`.
- It runs between two steps and visits the card in two stages (`ResidencyManager.aside`, `internals/memory.md`): while the model draws, the optimizer's state is on the host; before the VAE is
  loaded the model leaves as well, so the card holds least when the VAE is there, and everything is back before the next step (the round pays the model's trip both ways). The decode is whole, or in tiles
  when even that does not fit (`LatentDecoder`, shared with Decode Image). The residency's `after_side_passes` follows, so the next step is planned as before.
- The parts: `Denoising` (`engine/generate/denoising.py`, the loop to a latent, shared with Sampler), `ProgressSampler` (`engine/generate/progress.py`, one round: the visit and the decode),
  `ImageGrid` and `SheetPainter` (`engine/generate/grid.py`, the pictures side by side and how the sheet is painted), `RoundFiles` (`engine/generate/round_files.py`, where a round is written).
  The node (`nodes/generate/progress.py`) checks its inputs, builds these and answers the trainer's events.
- A round that fails (out of memory, anything else) stops the samples for the run with one warning; training goes on. A stop request abandons the round.
- Files: `<directory>/<name>/step000250_00_seed0.png` (the recipe and the step inside) and `sheet.png`, the whole grid in one picture (steps across, prompts and seeds down), rewritten after every round.
- The page: a `compare` display (`DisplayModule(kind="compare", value_key="grid")`), reported whole with every round as `{columns: [steps], rows: [{label, cells: [{path, full}]}]}`; a cell is a JPEG fitted into 512 px for the grid (`path`) and the picture at its own size for the click (`full`), both in
  `artifacts/<node uid>/` (`ArtifactFolder.put_shown`, named by a digest of the pixels, the same number of each kept). The node shows it in the editor too.
- The LoRA starters add it with `samples_every` (0 = off), `samples_prompts` (separated by `|`), `samples_negative`, `samples_seeds` and `samples_steps`; the options do not enter the resume identity.

## Adapter Stack

A list of LoRA files chosen with *Add* from a searchable picker over the loras folder, a strength and an on/off box each. The strengths are baked
in when the Sampler loads the denoiser.

- **Picker:** all typed words must match, matches are marked, ↑ ↓ Enter, Shift keeps it open; only the first 200 are drawn, with a count of the rest.
- **Rows:** laid out by the list's own width: the name over two lines, so the end of a long name is never cut off; the controls drop below it in
  a narrow card. The list sits in a block row of its own in the node (`ui.layout: "block"`, or any widget listed in `isBlockControl`: label above,
  the control at the full width).
- **Wheel:** over anything that scrolls by itself (this picker, an overflowing text box) the mouse wheel scrolls it and the canvas does not zoom
  (`graph/wheel.js`).
- **Reuse:** the same list control is used in the starter dialog and as an Apps field card; the picker and row layout are reusable parts:
  `lib/search.js`, `graph/search_picker.js`, `graph/list_row.js`.

## Checks

CPU-tested on tiny stand-ins (`check_generate`; Training Samples: `check_samples`). Not run on the card: `TESTING.md` 97 (SDXL), 105 (Anima), 107.2 (live preview), 109 (Training Samples).
