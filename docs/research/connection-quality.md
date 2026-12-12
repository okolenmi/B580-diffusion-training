# Connection quality by a cycle check (idea)

Status: tested on a toy, 2026-12-12: **not supported** in the form below. Owner's concept; code in `research/cycle/`, run with `python -m research.cycle.experiment` (about 4 minutes on a CPU).

## The idea

Real neurons seem to reject noise-like input; a neuron whose output the neighbours accept poorly adapts harder. Two rules: (1) an input range a neuron is adapted to,
(2) more mutability where the output fits the connected neurons badly. For a network: send layer 15's activation back to layer 14 through the reversed connections,
run layer 14 forward again, and compare the result with the original layer-15 activation. Connections where the difference is large are weakened.

## Reading of it

With `h15 = f(W h14)`, back-projection `h14' = Wᵀ h15` and `h15' = f(W h14')`, the difference `|h15' - h15|` is a **cycle-consistency (reconstruction) error of one
layer**. For a linear layer it is small only where `W Wᵀ` acts as identity on the activation, i.e. where `W` is close to a partial isometry on the data's subspace.

- Structured input lies in the subspace the weights were trained on, so it comes back almost unchanged; white noise has most of its energy outside it and
  comes back changed. So the error works as a **noise / out-of-distribution detector per layer** (as autoencoder reconstruction error does). That is rule (1).
- Rule (2) is a per-connection learning-rate or weight-decay factor driven by this error. Blame for one unit's error can be given to its incoming weights
  in proportion to `|W_ij h14_j|`; that is the gradient of the cycle loss, so the idea is an auxiliary layer-wise loss written as a plasticity rule.

## Where it can fail

- It rewards **keeping information**, not being useful. A layer that must throw information away (a denoiser removes noise; a bottleneck; ReLU) has a
  cycle error by design. In diffusion every layer sees noise at high `t`, so the error is large exactly where the model works hardest.
- Trivial solutions: weights toward an orthogonal map make the error zero without any task knowledge.
- Layers with norm, attention, skip connections and gating have no clean reverse; convolutions do (transposed convolution).
- Cost: one extra reverse and forward per checked layer. Checking one random layer pair per step is cheap.

## Related lines (named from memory, not read for this page)

Stacked and denoising autoencoders, ladder networks (layer-wise reconstruction), difference target propagation and feedback alignment (reverse paths that carry
learning signals), predictive coding (errors between a layer's prediction and the next), Forward-Forward (layer-local "goodness" on real versus noise data),
BCM / homeostatic plasticity (sliding input range per neuron), magnitude and saliency pruning.

## A test that costs little, before any training change

1. **Measure only.** On a trained model (the Hex Trainer's square twin, or a trained adapter), compute the cycle error per layer and per unit for clean-structured,
   noisy and shuffled inputs. Does it separate them?
2. **Compare with importance.** Does the error per connection predict what ablating the connection does to the loss? If not, it cannot guide weakening.
3. Only if both hold: use it as a per-parameter factor (learning rate or decay) on a small model, against the same model without it, same seed and budget.

Could also serve as a quality score for an adapter (connections that carry only noise), next to the existing `cleaner` addon.

## Result on the toy (2026-12-12)

Toy: 64-dimensional points on a 6-dimensional subspace (4 clusters), Gaussian noise 0.8, MLP 64-128-128-64 (ReLU), trained 3000 steps; the reverse path is the transposed
weights times a fixed scale. A toy with a known structure, **not** an image network: nothing here says what happens in a U-Net with norms, attention and skips.

1. **Detector: reversed or absent.** Chance that noise of the same norm has a larger round-trip error than structured input: 0.31 / 0.60 / 0.12 per layer (0.5 = nothing).
   Structured input had the larger error in two of three layers.
2. **Importance: wrong sign.** Per-unit error correlates *positively* with the cost of removing the unit (+0.7), because busy units have large absolute error (activity alone: +0.9).
   Per connection, the gradient of the round-trip loss on a weight correlates +0.2, the same as plain magnitude (+0.23). The idea expected a negative sign.
3. **Weakening by the error.** Removing 30 % of connections: lowest round-trip blame first 33x the full net's loss; highest blame first 3.95x (the idea's rule; better than
   random, 14x); smallest magnitude 1.20x; smallest |w| times activity 1.09x. The rule does not beat the plain baselines.
4. **Training.** Round-trip loss as an extra term: 0.001 slightly worse (0.0516 against 0.0492), 0.01 clearly worse, 0.1 collapses the network (error 1.5). Weakening weights of units by their
   round-trip error (decay 1e-2) gives 0.1191 at noise 1.4 against 0.1266 plain, but **the same decay for every unit gives 0.1192**: the effect is ordinary weight decay, not the error. Both cost accuracy at low noise (0.0271 and 0.0253 against 0.0168).

What it means: a layer that must discard information (a denoiser does) is penalised by a reconstruction-type check, as listed under "Where it can fail"; here it also
gave no usable noise detector. Not tried: a check on features that should be kept (bottleneck codes), scales or reverse paths other than the transpose, an image network,
the check as a score for a trained adapter's connections. Four seeds, one toy; the margins of the larger effects are far above the seed spread (about 0.001).
