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
| Trainer input `strengths` (optional); starter options `score_channel`, `score_at_middle`, `score_limit`, `score_normalise` | `nodes/train/trainer.py`, `starters/lora.py` |
| The step: the adapter gate becomes `timestep window x strength` per image (`PrepareInputs`) | `engine/step/phases.py` |
| The saved file's header holds `strength` (channel, points, limit, range of strengths) | `nodes/model/adapter_io.py` |

No adapter layer changed. The layers already multiply the adapter's output per image by the shared gate; for LoRA that equals scaling that
image's weights (`B A` is linear in the weights), so strength `m` on an image is the weights times `m` for that image only.
DoRA scales its update the same way, which is not the same as scaling its magnitude vector.

## The map

`strength = at_middle + limit * side`, where `side` runs from -1 at `low` through 0 at `middle` to +1 at `high`, each side scaled on its own
and clipped. Defaults: `middle` = median, `low`/`high` = the smallest/largest score, `at_middle` 1, `limit` 1 (strengths 0 to 2).
`normalise: rank` replaces the scores by their place among the images first. Images without a score train at `at_middle`.

## Why `at_middle` defaults to 1 and not 0

With the middle at strength 0 (the plain form of the idea) the images at the middle give the adapter no gradient, since the adapter is
switched off for them, and the adapter learns only from the extremes. Negative strengths also turn *everything* the adapter learned round,
the subject and the style as well as what the score measures. Keeping the middle at 1 trains the adapter on all images at about its own
strength; the score moves it up and down from there. The pure form (`at_middle` 0, `limit` 5) is still a setting. Weights scaled far from 1
leave what the network can use, so small limits are the safer start; the limit is not checked against anything.

## Reading the result

At generation, set the adapter's strength to the strength the score maps to (`Score Strength`'s summary and the file's `strength` header
give the points). Whether the strength then *measures* the score is a property to check, not to assume: generate the same seeds at several
strengths and measure the generated images with the same source (`Image Scores` with a measure). A strength that tracks a score the pictures
could not give away by caption (a measure such as brightness) is the clean test. A subjective score is confounded with everything that
correlates with it (subject, style, caption words); the adapter learns those too.

## Not built

A loss weight that compensates for small strengths; a training sample grid over strengths; separate identity and slider adapters (a normal
adapter, then a slider trained on the merged model, avoids the shared-weights compromise); image-pair training as in Concept Sliders.
