# To test on the B580

Everything the sandbox can check is checked there: `python run_tests.py` runs the trainer, backend, frontend and **browser** suites (the browser suite drives a real
server and Chromium on tiny CPU stand-ins; see `tests/README.md`). What is left is what only your card and real weights can answer. It is sorted by cost of being
wrong, not by when it was written. Do **Critical** and stop; the rest is optional and nothing is blocked by it. Delete an entry when it passes; if one fails, keep it
and paste the console lines. An AI on the PC can run most of it: `docs/tester-brief.md`.

`python run_tests.py trainer -- card` runs `tests/check_card.py` on the XPU: `engine` and `profile`; `python -m tests.check_card graph numerics` adds the other two parts (a `FAIL` from `numerics` is a finding of the acceptance lab, not a broken test). After the first full run (2026-12-02) ComfyUI rendered only black images until a reboot. To find out whether a part leaves the card in a bad state: reboot, run one part (`python -m tests.check_card engine`, then `profile`, `graph`, `numerics`, one at a time), render a picture in ComfyUI after each, and say which part, if any, is followed by black images.

## Critical (about 1 hour of your attention, plus one unattended run)

A change that breaks these breaks the foundation: a wrong picture, a wrong loss, a run that eats the machine.

### A. The unattended lab (start it and leave; an hour or two)
```
python -m accept run --out accept --models <models folder> --datasets <datasets folder> --dataset <dataset name> --file <checkpoint file name> \
  --output <output folder> --batch 2 --resolution 512 -- --param buckets.max_shapes=4
```
About 35 short runs in separate processes; finished scenarios are kept, so the same command continues after a stop. It writes `accept/verdict.md`: a pass or fail row
per check with the reason. Send `accept/verdict.md` and the `accept/matrix/*/run.log` of anything marked FAIL. Memory, nf4, features and allocator passed on 2026-11-24
(`docs/internals/acceptance-lab.md`); open from it: **determinism** (a FAIL names the first save where two same-seed runs part ways) and **speed** (two attention limits
were changed, expect green). On a SIGSEGV near the end of a profile send the core backtrace line.

### B. Quantization probe (about 10 minutes, no training)
`python -m accept quant-probe --models <models> --file <checkpoint> --precision nf4 int8 --resolution 512 --out probe`. Send `probe/quant-nf4.md` and `quant-int8.md`.
Pass: it finishes (the earlier run died of memory; fixed) and the whole-network error is small for int8 and sane for nf4 (the table names the worst block). If it still dies,
send the traceback and say whether it was the dense or the NF4 phase.

### C. Real weights through the apps page (about 45 minutes)
The pages, buttons, queue, Stop, Save now, history and the RAM admission are machine-checked; here only what needs the real model. Make apps from the starters (Apps, new,
pick the graph) with your checkpoint and datasets.
1. **SDXL picture** (starter *SDXL image generation*, 1024x1024, 25 steps, your prompt). The PNG is a picture that matches the prompt (not noise or a flat colour), the console
   has no error. The same recipe (seed, sampler, scheduler, guidance) in ComfyUI gives the same composition. Then 1536x1536: the decode falls back to tiles with a log line instead of failing.
2. **SDXL LoRA** (starter *SDXL LoRA*, your dataset, about 30 steps). Loss is finite and does not climb; *Save now* writes a file within a step or two; the finished adapter, put
   into *Adapter Stack* of the picture app at strength 0.8, changes the picture (strength 0 equals none).
3. **Anima picture** (starter `anima-image`, DiT, Qwen3 and VAE from your ComfyUI folders, 1024x1024, 30 steps, guidance 4, Euler / simple). A picture with the composition ComfyUI
   gives for the same prompt and seed (not identical pixels; this path was never compared). If it is wrong, the first suspects are the timestep given to the DiT (`s` as is) and
   the 16-channel latent normalisation. Report peak VRAM of sampling and of the Wan VAE decode (may need the tiled fallback at large sizes).
4. **RAM ceiling** (a short SDXL LoRA run with `memory.ram_max_mb` 3000): ends as **error** "host memory: the run holds N MB, over its ceiling of 3000 MB", outputs written before are
   intact; report N against `top`. Then a ceiling just above the real use (peak RES minus the mapped checkpoint): the run completes. The count is `RssAnon + RssShmem`, not RES.

## Optional (when it interests you; none of it blocks anything)

- **17. Padding default: compare three LoRAs.** Full runs, same seed, dataset and settings with `--pad-fill zero`, `mirror`, `mirror-signal` and `--param buckets.max_shapes=4` (padding is
  3 % of a canvas on average otherwise). The quick check passed (mirror costs x0.99 of zero). Compare loss at high noise and, more important, generations from the three with the same prompts
  and seeds: borders, symmetry artifacts, style strength. A symmetry measure helps: correlation of each generation with its horizontal flip, averaged over about 20 seeds. Tell me which
  default you pick and I set it. For a first look before spending hours: `python -m accept padding-sheet --images <a few images> --canvas 128x128 --count 4 --out sheet.png` (also `--sigma 0.2`).
- **29. NF4 training arms** (after B): `--param adapter.base_precision=nf4` (and once with `--param adapter.nf4_double_quant=true`), eager and `--set trainer.graph=true`, 100 steps with `--perf`:
  step time, peak memory, the `quantization` line, loss against native and int8. The accept lab's nf4 suite already passed (662 layers, 3012 MB saved, loss equal to int8's). Risk: `xpu-kernels`
  older than 0.3 has no NF4 kernel and `auto` falls back to the slow torch chain (a warning says so).
- **6b. Merge Adapter.** `Merge Adapter` node (Load Model -> Merge Adapter -> Inject Adapter) with a kohya LoRA, strength 1. Task line "Merging <file>"; step-1 loss differs from the unmerged
  run; strength 0 equals no merge node; another family's LoRA stops with "nothing ... matches".
- **6d. Auto caption.** On a dataset with uncaptioned images: `--auto-caption --set autocaption.limit=5`, then without the limit (needs `transformers` and network once). Captions written, a rerun says
  "0 captioned", the caption model's memory is gone before training.
- **90. Anima speed and memory.** `python -m run anima-lora ... --resolution 512 --steps 50 --graph` against the same without `--graph` (time per step, losses); then 1024 px batch 1 (peak, time per
  step); one 1024 px picture through `get_family("anima").load_vae(part, device="xpu")` (encode and decode time and peak).
- **103. Load Model dtype per part.** Denoiser bf16, VAE fp32, text encoders auto: the VRAM readout differs from all-bf16 by about the VAE's size; changing a text encoder's dtype rebuilds a persisted
  conditioning cache once.
- **107.2 with a real model.** the Sampler's *Live preview* addon at 1024x1024, on SDXL and on Anima: with `latent2rgb` the Preview Image card shows a blurry version of the final picture (same colours and layout, not noise or wrong hues) every 2 steps: report the extra time per step. With `vae` (VAE wired to the addon): report the extra time per preview and the peak VRAM; with a tight *VRAM budget* the card says once that previews stopped and the run finishes.
  (Wiring, frames, and same final picture are machine-checked.)
- **108. Standby worker (keep models loaded).** The `sdxl-image` starter keeps `runtime.keep_warm_min` at 5. Generate a picture, then a second one with only the seed changed: the second starts at once (no denoiser load in the run's journal lines) and its time per step is the same as the first's; report the two total times. Then (a) while the worker waits, start a different graph (another model, or a training run): it must start normally with the first worker gone from the card (check the card's memory), report how many seconds the start took longer; (b) after the minutes pass with no run, the card's memory falls back by itself (no process left in `ps`); (c) Stop during a second run ends the run and the worker; (d) run 10 pictures in a row and report the process's peak/reserved memory at the first and the tenth (fragmentation), and the *Stop* latency of a run on a reused worker. (Protocol, pool decisions, two jobs in one process, stale-model drop are machine-checked on a CPU.)
- **109. Training Samples on the card.** SDXL, a short real training with `--samples-every 25 --samples-prompts "<two prompts that use your trigger words>" --samples-seeds 2` at 1024 px. Check: (a) the first
  round is drawn before step 1 and the grid on the Training Samples node (and the monitor card) gains a column every 25 steps; (b) a round's time and its peak memory (`--perf` or the memory panel):
  the card must not rise above the level before the round at any moment, the VAE decode included (it was 8.8 GB to 10.5 GB), and the step time and the step's peak after a round must equal those before it;
  (c) the round's time, which now holds the model's trip to the host and back, and whether the decode went whole or in tiles (the journal); (d) host RAM with two prompts against four (each Encode Prompt node keeps its own text encoders on the host); (e) the pictures look like what the saved
  `step000025` adapter makes in ComfyUI with the same prompt and seed (a different sampler or size will differ; only the trend must agree). Anima: the same with the starter's `euler`.
- **110. A trained stage in a Sampler.** After a short training (any starter), wire the Trainer's `denoiser` output into a Sampler (with Encode Prompt, Decode Image, Save Image) in the same graph, or one after it. Check: the picture shows the trained adapter (compare with a Sampler on the saved file of the same step), and the run does not hold the adapter twice on the card at the end. The Sampling Settings starter wiring for Training Samples is part of 109.
- **111. Session and descriptions: same training as before.** On the card, SDXL, the `sdxl-lora-best` starter, the same seed and dataset, 200 steps, once at the commit before the stage work (`2690660`) and once now. Check: (a) the loss line agrees to the digits shown for the first steps (the model is now built inside the Trainer, so the allocation order differs; the numbers should not), (b) the adapter file has the same size and keys, (c) the step time and the step peak in the memory chart are the same within noise, and the card holds no more before step 1 than at `2690660`, (d) `--resume-every 50` stopped at step 100 and started again ends with the same adapter as an uninterrupted run (the state is now put back at `RunOpening`, ahead of the trainer's own preparation), (e) with `--ema 0.05,0.1` the `_ema` files are written beside each saved one, (f) in the graph editor, one Inject Adapter wired to two Trainers (give the second another seed or learning rate) trains two different adapters without an error about memory (the card holds two models; use a small run), (g) Save Adapter and Training Samples still write during the run when wired from the Trainer's `session`. Opening an old saved graph fails on the old Inject Adapter wires; that is intended.
- **112. Pictures and sockets in the page.** (a) Training Samples: a grid cell shows the small picture, a click opens the whole one (1024x1024 for a 1024 sampler), also for rounds drawn before an editor reload; (b) the Sampler in an image graph takes its settings from a Sampling Settings node, an image saved by it has `stages` in its metadata, and a LoRA saved by a training has `stages` in the file header; (c) in the graph editor a Trainer's `session` socket is square and the sockets of `model`, `denoiser`, `adapter`, `adapters` are dashed (available after the run), with the explanation in the tooltip. Not checked by a browser test (the suite did not finish in the sandbox).
- **102.1 Windows only.** The server console restores without taking focus on an error, and not again within 30 seconds (classic console and Windows Terminal). Skip while Windows is not used.

Experiments of the lab (hours each, research questions rather than checks) moved to `docs/experiments-to-run.md`.
- **113. Noise ranges.** On the card, pick a subset of the dataset (say 20 pictures with good composition and poor detail), give them 0-70% in the dataset page (select them, set the slider, Apply to all), and train the same starter, seed and steps three times: (a) without ranges (`range_soft` empty), (b) `range_soft 0` (hard edges), (c) `range_soft 0.1` (soft edges). Compare the samples of the ranged subjects (detail: does (b) or (c) stop learning their blur, does anything get worse at the clean end for the others) and the loss line. Also check: the Library tab shows the coverage bars and, with these ranges, names the clean end as thin only when fewer than 30% of the images reach it; the slider and the tile bar look right on your screen; step time is unchanged (the draw redraws on the host). Not checked: the effect on quality (nothing was trained with ranges), the look of the new Library tab.
- **114. Watch mode groups.** In the graph editor open Watch with a real training graph and start a run. Check: the trainer's monitor has tabs All / Overview / Loss / Speed / Memory (Step phases only appears if you switch it on), the loss chart is tall enough that the main line is readable with the log ends and the new rules inside the middle band, the chart stays readable while the window changes (50 / 100 / All), Training Samples sits under its own Pictures tab, and "New monitor" gives a view with group headings (Edit mode: "Standard layout" rebuilds it). Also: Watch opens on a Monitor tab, Views and Runs are their own tabs (check their toolbars and the run list read cleanly), and the round gear in Build mode stays round. Say what is still too small or in the wrong group; sizes and groups are one line per display. Not checked: the look with a real run (the browser check saw empty charts).
- **115. Auto VRAM budget.** With ComfyUI holding memory, start a run on `auto` (it may fail, which is fine), close ComfyUI, start the same graph again on `auto`: it should now run on the free card. Then run it to the end once and start it a third time: the Device memory chart's budget should be near the first run's peak plus 150 MB. The memory record of the earlier bad run (if the old server wrote one) is dropped by the first failure it causes, so one more failed start is possible right after updating. Not checked: the card itself (backend tests use scripted frames).
- **116. Kagami tagger on real images.** Add an Auto Tag node (graph editor) to a dataset graph, `folder` = the folder with `model_prob.onnx` and `selected_tags.csv`, `limit` 10, then look at 10 tag lists next to their images. Say: are the tags right (not just plentiful), does `looking at viewer` still over-fire (try `strict` = `looking at viewer=0.85`), what `cut -d, -f3 selected_tags.csv | sort | uniq -c` says about the categories, and the time per image. The summary line must say `tagger: onnx2torch on xpu, agrees with onnxruntime within ...`; if it says `onnxruntime on the CPU (torch on xpu not used: ...)`, send that reason whole (the real graph may use an operator onnx2torch lacks). Not checked here: the real model (only a stand-in with the same input and output names), onnx2torch on the real graph and the card, the real tag list's categories, the speed.
- **117. JoyCaption on the card.** First install oko-xpu-kernels from its current source (6-bit is unreleased; without it the run uses the slow torch chain). Add an Auto Describe node, `folder` = the JoyCaption folder, `limit` 5, `batch_size` 1, then 4. Say: the run summary (the backend must read `xpu_kernels`, with the number of layers converted, and the `card after loading` line: held, reserved, peak and what the card shows in use), host RAM peak while loading (`from_pretrained` reads 17 GB of bf16 to the CPU before conversion), card memory peak, seconds per image at both batch sizes, and whether the 5 descriptions are good next to their images. Try `quantize_head`, and `none` only if the card or host can hold it. If the run reports `0 captioned` or stops with `the captioner failed on 3 images in a row`, send the `first error:` text whole (exception type, message, file:line). If the load fails, the error carries a `load trace:` (every 8 converted layers: allocated, reserved, free in pieces, process, card in use); send those lines whole, they show where the card fills. If it fails at `model.model.language_model`, send the error: that attribute path is assumed (it holds on transformers 5.26 with a tiny model). Not checked here: the real model, the real processor, the kernels on this path, speed, memory, quality.
- **118. Caption images dialog with the real models.** After 117 passes: open a dataset, **Caption images…**, tick both steps, give both folders, set Limit 10 and press Caption. Say: the pill and the dialog's step names while it runs, whether Stop works in each step, the final summary lines, and the tags and descriptions that appeared (on a tile and in the caption editor). Press Caption again with Limit 0: only the remaining images may be captioned, and the first ten must be left alone. Try a wrong folder: the failure must name it. Not checked here: any run with the real models, Stop during a step, memory at the second model's load.

## Not listed on purpose

Machine-checked by `python -m tests.browser` (what a failing run would show is in each file's docstring), or settled by ordinary use, which will hit them far sooner than a checklist:

| was | now |
|---|---|
| 96 start, Settings, Help | `check_pages` (tiles, getting started, recent runs, refused folder on its field, delete history asks twice and is off during a run, help search and sidebar). Not checkable here: `different environment` row |
| 97 image generation | `check_generation` (picture, recipe chunk, batch seeds, adapter stack, Stop, size refusal) plus Critical C.1 for the real weights |
| 98, 104 apps editor, field cards | `check_board` (sections, tabs, Place in, Undo, Delete, save/reload, Phone view, File drop-down). Dragging cards by hand is left to use: a bad drag is seen at once |
| 99, 100 Save now, status, history, queue | `check_runs` |
| 101 RAM ceiling | `check_runs` (enforced, admission refusal); real use in C.4 |
| 102.2-102.4 dataset click, console | `check_pages` (the 3000-picture scroll is left to use) |
| 105 Anima generation | `check_generation` (runs, size rule) plus C.3 |
| 106 apps own their graph | `check_apps` |
| 107.1 pictures and resize | `check_editor` |
| 18 epochs cosine bullet | `check_engine` (a schedule without a length follows the run) |
| 76 import a console graph, 92 loss chart, 93 Build/Watch | use; report what annoys you when it does |
| 81 shared weights on the card | answered in `docs/internals/parallel-runs.md` (G1 failed) |
| 30 padding sheet by eye | folded into 17 |

`python -m accept judge <folder with matrix/> speed` judges a bundle from `python -m perf hwcheck` without running anything.
