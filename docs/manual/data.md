# Data and shapes

Part of the trainer manual (`../MANUAL.md` has the short version). Status: `verified` = run on the B580, `untested` = unit-tested in the sandbox only.

| Item | What it does |
|---|---|
| Auto caption | `--auto-caption` (model and options: `--param autocaption.model_id=...`, `prefix`, `suffix`, `lowercase`, `limit`, `overwrite`, `channel`) | Before training, a Hugging Face image-to-text model (BLIP base by default) writes captions into the dataset's library for images whose caption is empty, so a captionless set stops giving cross-attention one constant conditioning. Resumable (only empty captions are written), commits as it goes, frees the model afterwards. Backends are pluggable (`register_captioner`). | Time for one pass over the images, once; downloads the model on first use. | untested on a real model (logic verified with a stub) |
| Auto tag (the `Auto Tag` node in the graph editor) | Writes tags into the `tags` channel with an ONNX tagger: the folder (`folder`) holds `model_prob.onnx` and `selected_tags.csv` (Kagami-24k; a WD tagger in the same layout should work). `threshold` (0.4; Kagami's card gives 0.37 and 0.54 as the best values for two measures), `strict` (`looking at viewer=0.85, solo=0.6`: a higher bar for tags the model over-reports), `exclude`, `categories` (0 = general), `max_tags`, `batch_size`. Runs on the CPU (onnxruntime), so it does not take card memory. Like Auto caption it only fills empty captions and resumes. | Minutes per thousand images on a CPU (not measured) |
| Auto describe (the `Auto Describe` node) | Writes a description into the `desc` channel with JoyCaption Beta One: `folder` is the folder of the downloaded model (config.json and the safetensors shards). `style` picks the question (descriptive, casual, sd_prompt, booru_tags, or `custom` with your own prompt). With `quantize` = `sixbit` the language layers are stored as 6-bit weights, about 7.5 GB in all, so it fits a 12 GB card; `quantize_head` also converts the output layer. `batch_size`, `max_new_tokens`, `temperature`. Install the xpu-kernels package from the current source, otherwise the slow torch fallback is used (the run summary names the backend). Fills only empty captions and resumes; the summary ends with what the card holds after loading. | Not measured; needs a GPU |
| Caption images (button in a dataset's header) | Opens a dialog that tags and describes the dataset (or one set of it, with an optional limit) in one run: tick **Tags** and/or **Description**, give the folder of each model (remembered), press Caption. It runs as an ordinary run, so it waits for the card to be free, can be stopped from the dialog and shows in the console; only images without that caption are captioned (unless *Replace existing captions* is on), so a stopped or failed run is continued by pressing Caption again. The same graph can be made in the editor from the starter *Caption a dataset*. | Not measured with the real models |
| `latents.base` / `--resolution` | Short side in pixels (768 = SDXL-ish low budget, 1024 full). |
| `latents.max_aspect` (2.0) | Longest side is at most this times base. |
| `buckets.multiple` | Latent padding multiple (4 latents = 32 px). |
| `buckets.max_shapes` | See VRAM/Speed. |
| `buckets.batch_area` | See VRAM. |
| `buckets.pack` | See VRAM (fewer short batches). |
| `buckets.keep_incomplete` | Train on a short last batch (a shape of its own: costs a compile) or drop it. |
| `batcher.shuffle` | Shuffles batches. Same-shape batches arrive in clumps of up to 4. |
| `data:` line (console) | Epoch size, shapes, short batches, packed and dropped samples, padding share (of what the plan really runs); check it after changing any of the above. |
