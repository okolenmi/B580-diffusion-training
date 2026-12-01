# Generation

Text to image for SDXL and Anima. The sampler, tiling and recipe store live in `engine/generate`; the nodes in `nodes/generate`; the lab uses the
engine parts from there. Starters: `sdxl-image` and `anima-image`.

## Nodes

| Node | Does |
|---|---|
| Encode Prompt | text to a conditioning handle through the family |
| Sampler | the denoising loop; holds the denoiser on the card between runs (below) |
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

CPU-tested on tiny stand-ins (`check_generate`). Not run on the card: `TESTING.md` 97 (SDXL), 105 (Anima), 107.2 (live preview).
