# Measurable adapter: strength follows a score

Every image can carry a number (how bright, how well drawn, how much of a style). During training the adapter is applied to that image at
a strength computed from the number, so the saved adapter's strength becomes a dial for what the number measures. Related published work:
[Concept Sliders](https://arxiv.org/abs/2311.12092) (an adapter whose scale is the slider, trained from text-defined or image-pair
directions) and [Text Slider](https://arxiv.org/html/2509.18831v1). Both were known here from search titles and from memory, not read; what
is claimed below about the method is this design's own reasoning, not their results.

## Parts

| Part | Where |
| --- | --- |
| Scores: table `scores(id, channel, value)`, `ImageSet.scores[channel][id]`, `ImageLibrary.set_scores` | `data/library.py` |
| `Image Scores` node: fills a channel from the pixels (`brightness`, `contrast`, `saturation`, `warmth`, `sharpness`), a CSV/JSON of `name,value`, or a `.score.txt` beside each image | `nodes/dataset/scores.py`, `data/score_sources.py` |
| `Score Strength` node: `StrengthSpec` (middle, low, high, `at_middle`, `limit`, `normalise`) -> `Strengths` (image id -> multiplier); output `strengths` | `nodes/dataset/scores.py`, `data/scores.py` |
| `Concept Strength` node: the same for a concept that cannot be measured, two sides by caption words and/or sets of the library (`Sides`) | `nodes/dataset/scores.py`, `data/concepts.py` |
| Trainer input `strengths` (optional); starter options `score_channel`, `score_at_middle`, `score_limit`, `score_normalise` | `nodes/train/trainer.py`, `starters/lora.py` |
| The step: the adapter gate becomes `timestep window x strength` per image (`PrepareInputs`) | `engine/step/phases.py` |
| The saved file's header holds `strength` (channel, points, limit, range of strengths) | `nodes/model/adapter_io.py` |

No adapter layer changed. The layers already multiply the adapter's output per image by the shared gate; for LoRA that equals scaling that
image's weights (`B A` is linear in the weights), so strength `m` on an image is the weights times `m` for that image only.
DoRA scales its update the same way, which is not the same as scaling its magnitude vector.

## The map

`strength = at_middle + limit * side`, where `side` runs from -1 at `low` through 0 at `middle` to +1 at `high`, each side scaled on its own
and clipped. Defaults: `middle` = median, `low`/`high` = the smallest/largest score, `at_middle` 0, `limit` 1 (strengths -1 to 1).
`normalise: rank` replaces the scores by their place among the images first. Images without a score train at `at_middle`.

## The middle is what the model already does

`at_middle` 0 makes the adapter the *change along the score*: an image at the middle is the plain model, the adapter's output is multiplied
by 0 for it, and it teaches nothing. This is right when the middle really is where the model already is. The strengths on the two sides
then cancel whatever the dataset has in common, so a dataset-wide style (its difference from the model) is **not** learned; only the
direction of the score is. When the dataset's median image is not what the model would draw, the adapter still learns the direction, but
the middle strength is then not the plain model's picture.

To put the middle where the model is, wire `reference` of `Score Strength`: pictures the model draws itself (generated without the adapter
from prompts like the dataset's, added as a dataset on the Datasets page, scored with the same channel and measure). Their median is the
middle. If it falls outside the dataset's scores the node says so: the model already draws beyond the data on that side and that direction
cannot be taught from this set.

`at_middle` 1 is the other choice: the average image trains at the adapter's normal strength, the score moves it from there, and the
adapter also learns what the dataset shares. Weights scaled far from 1 leave what the network can use, so small limits are the safer start;
the limit is not checked against anything. Images close to strength 0 give almost no gradient (it grows with the strength); the node
warns when more than 40% of them are within 0.1 of 0.

## Concepts that cannot be measured: two sides

`Concept Strength` is the coarse form: pictures with the concept train at `+limit`, pictures with its opposite (or without it) at `-limit`,
the rest at 0 (or on a side, `rest`). The sides come from caption words (whole words or phrases, any case), from sets of the library, or both;
a picture on both sides stays neutral. It builds the same `Strengths` as `Score Strength`, with the points fixed at -1, 0, +1.

Why the opposite side matters (the reasoning of this design, not a measurement): the adapter's output is the weights times the strength,
so at +1 and -1 it must produce the concept and its reverse from the *same* weights. Whatever is the same on both sides (the dataset's style,
the subject, the caption words both sides share) would need the output to be even in the strength, which a scaled weight cannot give;
it can only follow the direction, so those parts of the weights get gradients that cancel and fade. That holds exactly only when the sides
balance, so `balance` (on by default here, option on `Score Strength`) weights the loss until the weighted strengths sum to zero (equal
sides with equal numbers; the rarer side counts more otherwise). The network is not linear in its weights, so it is a pressure, not a guarantee.
Weights that cannot make a proper opposite are exactly the ones expected to fade; if the opposite of the concept is ill-defined (the negative
side is just "other things"), the adapter learns that mixture as its negative direction.

## Reading the result

At generation, set the adapter's strength to the strength the score maps to (`Score Strength`'s summary and the file's `strength` header
give the points). Whether the strength then *measures* the score is a property to check, not to assume: generate the same seeds at several
strengths and measure the generated images with the same source (`Image Scores` with a measure). The `strengths` field of `Training Samples` draws every prompt at the strengths you list (for example `-1 0 1`), one row each, so the dial can be watched during the run. A strength that tracks a score the pictures
could not give away by caption (a measure such as brightness) is the clean test. A subjective score is confounded with everything that
correlates with it (subject, style, caption words); the adapter learns those too.

## Not built

A loss weight that compensates for small strengths; separate identity and slider adapters (a normal
adapter, then a slider trained on the merged model, avoids the shared-weights compromise); image-pair training as in Concept Sliders.
