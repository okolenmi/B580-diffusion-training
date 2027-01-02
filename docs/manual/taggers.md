# Tagger models: which files to download

Reference for the tagger captioners (`../manual/data.md` says how they read a folder). Put each model in its own folder and point `folder` at it. Only the listed files are read; the rest of a repository is not needed. File names and sizes were read from the repositories' file lists on 2026-12-10 and 2026-12-11.

| Tagger | Folder must hold | Size | Not needed | Tags |
|---|---|---|---|---|
| [Kagami-24k](https://huggingface.co/Redstonexs/kagami-24k) | `model_prob.onnx`, `selected_tags.csv` | | | 24,000 general tags; no characters, copyright or artists |
| [WD EVA02-Large v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) ([files](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/tree/main)) | `model.onnx`, `selected_tags.csv` | 1.26 GB + 308 kB | `model.safetensors`, `model.msgpack`, the json configs | general, characters, ratings; data up to 2024-02-28 |
| [WD ViT v3](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3) | the same two files (file list not checked) | | | same vocabulary family |
| [PixAI v0.9](https://huggingface.co/pixai-labs/pixai-tagger-v0.9), ONNX conversion [deepghs/pixai-tagger-v0.9-onnx](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx) ([files](https://huggingface.co/deepghs/pixai-tagger-v0.9-onnx/tree/main)) | `model.onnx`, `selected_tags.csv`, `preprocess.json` (required: it says how the picture is prepared) | 1.27 GB + 597 kB + 557 B | `README.md`, `meta.json`, `categories.json`, `thresholds.csv`, `sample.webp`; the original repo has only a PyTorch `weights.pt` | 9,741 general, 3,720 characters; 2025-01 snapshot; card thresholds 0.30 general, 0.85 characters |
| [Camie Tagger v2](https://huggingface.co/Camais03/camie-tagger-v2) ([files](https://huggingface.co/Camais03/camie-tagger-v2/tree/main)) | `camie-tagger-v2.onnx`, `camie-tagger-v2-metadata.json` | 789 MB + 7.77 MB | `camie-tagger-v2.safetensors`, `app/`, `game/`, `training/`, `images/`, the `.bat` files, `setup.py` | about 70k: 30.8k general, 27.0k characters, 5.4k copyright, 7.0k artists; test data to 2024-09; card threshold about 0.49; GPL-3.0 |

Where the code takes its conventions from, since a model card rarely states them:

| Tagger | Picture preparation | Source read |
|---|---|---|
| Kagami | 448 px, long side bicubic, centred on white, BGR, `[3, H, W]` in -1..1 | the model card |
| WD | model input is `[N, H, W, 3]`: BGR, 0..255, padded white | [WD tagger demo app](https://www.huggingface.co/spaces/SmilingWolf/wd-tagger/blob/main/app.py) |
| PixAI | stretched to 448 x 448, RGB, mean and std 0.5 | `preprocess.json` in the folder |
| PixAI (output) | the output as wide as the tag list, preferring the one named `prediction` (probabilities) over `logits`; the 1,024-wide `embedding` is never used. Names and widths come from the demo handler code (`prediction` is the output it reads) and the user's failed run; not run here on the real weights | [Multi-Tagger handler](https://huggingface.co/spaces/Werli/Multi-Tagger/blob/main/modules/pixai.py) |
| Camie | 512 px, long side Lanczos, padded (124, 116, 104), RGB, ImageNet mean and std; second output (refined logits) with a sigmoid | [Camie demo app](https://huggingface.co/spaces/Camais03/camie-tagger-v2-app/blob/main/utils/onnx_processing.py) |

Other taggers looked at and not built: [animetimm convformer dbv4](https://huggingface.co/animetimm/convformer_b36.dbv4-full) (12,476 tags with 3,247 characters, data to 2025-11, `selected_tags.csv` layout, gated, no ONNX file name on the card), [haruka-tagger-alpha](https://huggingface.co/KaraKaraWitch/haruka-tagger-alpha) (98,726 tags including 31k characters and 38k artists, tags in a json file), [cl_tagger](https://huggingface.co/Nonene/cl_tagger/blob/main/README.md) (42k tags, preprocessing not on the card), [Camie v1](https://huggingface.co/Camais03/camie-tagger).

None of these four has been run on a real model by the code's author; `TESTING.md` item 124 holds the comparison to do.
