# Internals

How the harder parts work. Each page describes the code as it is; open questions and measurements point to `../experiment-results.md`.

| Page | Covers |
|---|---|
| [`generation.md`](generation.md) | the sampler, live preview, the adapter stack, the denoiser shelf |
| [`standby-worker.md`](standby-worker.md) | keeping the denoiser on the card between runs |
| [`backend.md`](backend.md) | what the server does, by feature |
| [`frontend.md`](frontend.md), [`apps-page.md`](apps-page.md) | the pages, the graph editor, the Apps page |
| [`memory.md`](memory.md) | budget, residency, levers, the ledger, admission |
| [`addons.md`](addons.md) | optional parts of a node, event scopes |
| [`parallel-runs.md`](parallel-runs.md) | modes, planned runs, why weights are not shared |
| [`backend-measurements.md`](backend-measurements.md) | the numbers behind backend constants: ledger defaults, upload streaming, scratch sizes, signal handling |
| [`measurable-adapter.md`](measurable-adapter.md) | image scores and the per-image adapter strength that follows them |
| [`test-audit.md`](test-audit.md) | the ledger of the test audit: which tests are reviewed, what changed (suspicious findings go to [`../issues-found.md`](../issues-found.md)) |
| [`kernels.md`](kernels.md) | int8 and NF4 frozen weights and the `xpu-kernels` dependency |
| [`capturable-attention.md`](capturable-attention.md) | attention under graph capture |
| [`perf-lab.md`](perf-lab.md), [`acceptance-lab.md`](acceptance-lab.md) | the two measurement tools (`python -m perf`, `python -m accept`) |
| [`anima-model-facts.md`](anima-model-facts.md) | what is known about the Anima files |
| [`clip-vae-schedules.md`](clip-vae-schedules.md) | what hardware taught about CLIP, VAE and schedules |
