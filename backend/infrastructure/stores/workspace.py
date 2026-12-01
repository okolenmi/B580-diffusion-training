"""WorkspacePaths -- where things are: the one place that answers it.

The server, the launch path, the asset and dataset stores and the settings page all ask this class, so they cannot disagree about the same
machine. It reads three inputs and never writes any: ``env`` (the process environment, with ``.env`` already filled in at start-up, see
``environment/env_file.py``), ``settings_kv`` (the settings store's raw getter, read fresh on every access so a change shows at once; without it,
as in tests, only environment and defaults resolve) and the process's working directory.

Tier order, deliberate:

* ``comfy_dir`` / ``venv_python``: environment and workspace conventions first, the stored setting last -- a freshly edited ``.env`` must win
  over a value somebody chose in the UI months ago.
* ``checkpoints_dir`` / ``loras_dir``: the stored setting first -- it exists to point somewhere other than the detected layout.
* ``models_dir``: one key for the whole model tree, consulted only when neither specific setting is set. It is the knob for "this app does not
  live inside a ComfyUI checkout"; ComfyUI's layout is the default, not an assumption baked in.

``comfy_dir`` is the only resolver that can fail (``RuntimeError`` when nothing identifies a ComfyUI install). The model directories derive from
it and raise the same way rather than invent ``<project>/checkpoints``: a directory nobody chose reads as configured when nothing is. Callers
that merely benefit from a ComfyUI checkout use ``comfy_dir_or_none``.

``runs_dir=`` moves the run artifacts (tests). ``dirs=`` pins directories in code, see :class:`WorkspaceDirs`.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

GetSetting = Callable[[str, str], str]


@dataclass(frozen=True, slots=True)
class WorkspaceDirs:
    """Directories pinned in code, each ``None`` meaning "resolve as usual".

    This app reads and writes inside another project's layout (ComfyUI's ``models/``) and the repository's ``datasets/``. Anything that is not
    that layout (a mounted volume, a container) names the directories here in one call instead of knowing three setting keys and how they
    relate. ``comfy`` is the trainer's working directory and is coupled to the rest the same way. Run artifacts are ours alone: ``runs_dir=``.
    """

    comfy: Path | None = None
    checkpoints: Path | None = None
    loras: Path | None = None
    datasets: Path | None = None


class WorkspacePaths:
    def __init__(
        self,
        project_root: Path,
        *,
        runs_dir: Path | None = None,
        settings_kv: GetSetting | None = None,
        dirs: WorkspaceDirs | None = None,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> None:
        self._root = project_root
        self._runs_dir = runs_dir
        self._settings_kv = settings_kv
        self._dirs = dirs or WorkspaceDirs()
        self._env = os.environ if env is None else env  # the live process environment unless a caller gives its own
        self._cwd = cwd

    def _setting(self, key: str) -> str:
        return "" if self._settings_kv is None else self._settings_kv(key, "")

    def _stored_dir(self, key: str) -> Path | None:
        value = self._setting(key)
        return Path(value) if value and Path(value).is_dir() else None

    @property
    def project_root(self) -> Path:
        return self._root

    # -- ComfyUI and the interpreter -------------------------------------

    @property
    def comfy_dir(self) -> Path:
        """The trainer's working directory. Raises ``RuntimeError`` when no install can be identified (the settings page reports that as null)."""
        if self._dirs.comfy is not None:
            return self._dirs.comfy
        try:
            return self._detected_comfy()
        except RuntimeError:
            stored = self._stored_dir("comfy_dir")
            if stored is None:
                raise
            return stored

    def _detected_comfy(self) -> Path:
        configured = self._env.get("COMFY_DIR")
        if configured and Path(configured).resolve().exists():
            return Path(configured).resolve()
        cwd = Path.cwd() if self._cwd is None else self._cwd
        if (cwd / "comfy").exists():
            return cwd.resolve()
        beside = self._root.parent / "ComfyUI"  # the original layout: ComfyUI and this project side by side
        if beside.exists():
            return beside.resolve()
        raise RuntimeError("Cannot find ComfyUI directory. Set COMFY_DIR (environment or .env), choose it in Settings, or run from the ComfyUI directory.")

    @property
    def comfy_dir_or_none(self) -> Path | None:
        try:
            return self.comfy_dir
        except RuntimeError:
            return None

    @property
    def venv_python(self) -> str:
        # A *configured* interpreter is used as-is, never silently substituted: a stale value fails loudly at spawn instead of the trainer
        # quietly running under another Python than asked. Convention only fills in when nothing was chosen.
        configured = self._env.get("VENV_PYTHON", "") or self._setting("venv_python")
        if configured:
            return configured
        relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
        for folder in (self._root / "venv", self._root.parent / "venv"):
            if (folder / relative).exists():
                return str(folder / relative)
        return "python"

    # -- model and data directories --------------------------------------

    @property
    def models_dir(self) -> Path | None:
        """The stored "model files live over here" root, or None (the caller decides what unset means)."""
        return self._stored_dir("models_dir")

    @property
    def checkpoints_dir(self) -> Path:
        return self._model_dir("checkpoints", self._dirs.checkpoints)

    @property
    def loras_dir(self) -> Path:
        return self._model_dir("loras", self._dirs.loras)

    def _model_dir(self, name: str, pinned: Path | None) -> Path:
        if pinned is not None:
            return pinned
        stored = self._stored_dir(f"{name}_dir")
        if stored is not None:
            return stored
        models = self.models_dir
        return (models if models is not None else self.comfy_dir / "models") / name

    @property
    def datasets_dir(self) -> Path:
        return self._dirs.datasets if self._dirs.datasets is not None else self._root / "datasets"

    @property
    def artifacts_dir(self) -> Path:
        """The pictures nodes leave for pages."""
        return self._root / "artifacts"

    # -- run artifacts ---------------------------------------------------

    @property
    def runs_dir(self) -> Path:
        return self._runs_dir if self._runs_dir is not None else self._root / "runs"

    def run_dir(self, run_id: int) -> Path:
        return self.runs_dir / f"run_{run_id}"

    def log_path(self, run_id: int) -> Path:
        path = self.run_dir(run_id) / "log.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
