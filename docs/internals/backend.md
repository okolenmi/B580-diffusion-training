# Backend features

What the server does, by feature. Layers and processes: `../architecture.md`; the numbers behind its constants: `backend-measurements.md`.

- **Graphs:** validated and run in a child process (`decisions/0008-graph-run-in-a-child-process.md`).
- **Memory admission** and **parallel runs** (`auto`, `parallel`, `queue`), planned runs: `memory.md`, `parallel-runs.md`.
- **Runs:** history and per-run curves.
- **Journal:** the system console is the server's journal (`contracts/journal.md`). It is kept across reloads, tabs and restarts and holds the
  server's warnings and errors, how every run began and ended and why, node warnings, and the pages' own lines.
- **Console window:** it is restored when an error is logged while it is minimised (Windows; `TESTING.md` 102).
- **Image libraries and settings.**
- **Where things are:** one class, `WorkspacePaths` (`backend/infrastructure/stores/workspace.py`), answers it for the launch path, the stores and the settings
  page. ComfyUI: `COMFY_DIR`, then the working directory, then a `ComfyUI` folder beside the project, then the stored setting. Interpreter: `VENV_PYTHON`,
  the stored setting, a `venv` folder, plain `python`. Checkpoints and LoRAs: the stored folder, the stored models root, ComfyUI's `models/`; with none of
  them it raises instead of inventing a folder. `.env` (`.env.example`) is read once by `python -m backend.cli`; real environment variables win over it.
- **Installer:** graphics card, a new or an existing virtualenv with a pinned install of torch from the Intel XPU index, tokenizer files, the
  models folder; ComfyUI is optional. The server restarts into the chosen environment, and setup reopens when that environment is deleted
  (`decisions/0007-installer-as-browser-surface.md`).

The backend suite runs on Python 3.13 and 3.14.
