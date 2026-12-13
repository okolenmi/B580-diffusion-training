# Idea log

Newest first. One row each; a page of its own once it is planned.

| Date | Idea | Status | Page |
|---|---|---|---|
| 2026-12-12 | **Connection quality by a cycle check.** Send a layer's activation back through the reversed connections, run forward again, weaken connections where the result differs from the original (neurons rejecting noise-like input, mutating more when their output fits neighbours badly) | tested on a toy twice: with the transposed weights it fails; with a learned feedback path the *detector* works (AUC about 1), the training signal gives nothing over weight decay | [connection-quality.md](connection-quality.md) |
| 2026-12-12 | **Hexagonal sampling for the network.** Pixels on a square grid have two neighbour distances (side and diagonal); a hexagonal lattice has six neighbours at one distance. Test it first as a small student against a square twin with the same budget | trainer built (no teacher loss yet); not yet run on real data; the Hex VAE Trainer is built (tiny CPU checks only; [page](hex-grid.md#the-vae-owners-design-2026-12-12)); the denoiser does not yet read its latents | [hex-grid.md](hex-grid.md) |
| 2026-12-12 | **Hexagonal layers in depth** (a 3D close-packed lattice, 12 equal neighbours: 6 in the layer, 3 above, 3 below): a neuron sees the layers before and after it, so it can correct itself, at the price of more computation per pass. Only after the 2D result | idea | [hex-grid.md](hex-grid.md#3d-and-depth) |
| 2026-12-11 | Other optimizers: Lion, Prodigy, LoRA-RITE; first an LR sweep and the noise floor with the optimizers that exist (Muon is built and was tried once: speed equal to AdamW, quality unclear) | idea | [`../experiments-to-run.md`](../experiments-to-run.md) |
