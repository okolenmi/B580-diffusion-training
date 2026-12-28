# Noise ranges per image

An image may carry a *noise range*: the part of the noise scale it may teach, as the clean fraction (0 pure noise, 1 a clean picture).
A picture with a good composition and poor detail gets 0-70%: it is never shown at the clean end, where the model would learn its
blur. No range means all of the scale. A range covering the whole scale is stored as none.

## Where it lives

- Data: table `ranges(id, low, high)` of the library (`data/library.py`); `ImageSet.ranges` in a snapshot; `LatentSet.ranges` after the
  latent cache (`data/latent_cache.py`). Ranges do not change a latent, so they are not part of the cache identity.
- Switch and behaviour: the `windows` slot of the Noiser, filled by the **Noise Windows** addon (`nodes/dataset/addons.py`,
  `data/noise.py: NoiseWindows`). Without it the ranges are ignored, which is the way to compare a run with and without them on one dataset.
  Starter option `range_soft` (`--range-soft`): empty = off, a number = on with that soft edge.
- The window is a part of the Noiser's own range (its `low` and `high`), 0 = its clean end.

## How a draw is confined

- Regions (`strata` / `even`): the copies of an image spread over the image's own window, so one step still covers the window evenly.
- Every other draw (the policy's distribution, listed values, the balance's steering) is drawn as usual and redrawn when it falls outside
  the window (32 tries; then drawn uniformly from the window), so the distribution keeps its shape inside the window. Listed values
  that miss the window are replaced.
- Soft edge `s` (addon parameter, default 0 = hard): the window is widened by `s` of the scale on both sides, never past the ends, and
  a sample drawn in the widened part gets the loss weight of a smoothstep falling from 1 at the window's edge to 0 at the widened edge.
  The weight travels in the batch as `weight` (`engine/step/loss.py: extra_weights`, multiplied with the time balance's weights). It is
  not part of the reported loss, so arms with and without it compare. With a soft edge every batch carries `weight`, ones for images
  without a range, so a captured step keeps its shape.

## Reading the result

The images do not teach outside their window, and nothing protects what the model already knows there. A part of the scale reached by
few images counts for less than the rest (the sample share of that part falls), and a part reached by none is not trained. The dataset's
page, with nothing selected, draws the coverage and names thin and empty parts; it is a warning, the run is not stopped. A global range (the same for
every image) is a different thing and was found harmful: training only one direction of the scale damages the other.
