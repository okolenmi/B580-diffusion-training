"""WorkspacePaths: the one policy for where ComfyUI, the interpreter and the model directories are, and the `.env` that feeds it.

Every case runs against an explicit environment (`env=`) and working directory (`cwd=`) in a scratch tree, so nothing here describes the
machine the suite runs on. The settings page and the launch path must answer alike, so the first section checks them against each other.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.application.ports.settings_store import SettingsChanges
from backend.infrastructure.environment.env_file import fill_environment, read_env_file
from backend.infrastructure.persistence.sqlite import SqliteDatabase
from backend.infrastructure.stores.settings_store import SqliteSettingsStore
from backend.infrastructure.stores.workspace import WorkspaceDirs, WorkspacePaths
from backend.tests.support import check, finish


def resolved(read):
    """The answer, or None when resolution raised (the right answer on a machine where nothing identifies ComfyUI)."""
    try:
        return read()
    except RuntimeError:
        return None


def scratch() -> Path:
    return Path(tempfile.mkdtemp(prefix="workspace-paths-")).resolve()


def project() -> Path:
    """A project root with nothing around it: no sibling ComfyUI, no venv."""
    root = scratch() / "project"
    root.mkdir()
    return root


# ==========================================================================
print("-- the one ComfyUI the user told the settings page about --")

root = project()
database = SqliteDatabase(root / "backend.db")
database.initialize()
store = SqliteSettingsStore(database, root, env={})
paths = WorkspacePaths(root, settings_kv=store.get, env={}, cwd=root)

comfy = root / "ComfyUI"
(comfy / "models" / "checkpoints").mkdir(parents=True)
(comfy / "models" / "loras").mkdir(parents=True)

check(resolved(lambda: paths.comfy_dir) is None, "with nothing configured comfy_dir resolves to nothing, not to a guess")
check(resolved(lambda: paths.checkpoints_dir) is None, "and the model directories do not invent <project>/checkpoints either")

store.update(SettingsChanges(comfy_dir=str(comfy)))
check(paths.comfy_dir == comfy, f"the stored comfy_dir is used ({paths.comfy_dir})")
check(paths.checkpoints_dir == comfy / "models" / "checkpoints" and paths.loras_dir == comfy / "models" / "loras",
      "and the model directories derive from it")
view = store.read().resolved
check(view["comfy_dir"] == str(paths.comfy_dir) and view["checkpoints_dir"] == str(paths.checkpoints_dir) and view["loras_dir"] == str(paths.loras_dir),
      f"the settings view reports exactly what resolution returns (view: {view})")

# ==========================================================================
print("\n-- the stored override tiers, in order --")

elsewhere = root / "elsewhere"
(elsewhere / "checkpoints").mkdir(parents=True)
(elsewhere / "loras").mkdir(parents=True)
store.update(SettingsChanges(checkpoints_dir=str(elsewhere / "checkpoints"), loras_dir=str(elsewhere / "loras")))
check(paths.checkpoints_dir == elsewhere / "checkpoints" and paths.loras_dir == elsewhere / "loras", "a stored checkpoints_dir / loras_dir beats ComfyUI's layout")

models_root = root / "srv" / "models"
(models_root / "checkpoints").mkdir(parents=True)
(models_root / "loras").mkdir(parents=True)
store.update(SettingsChanges(checkpoints_dir="", loras_dir="", models_dir=str(models_root)))
check(paths.checkpoints_dir == models_root / "checkpoints" and paths.loras_dir == models_root / "loras", "models_dir supplies the tree when the specific keys are unset")

never = root / "never-created"
with database.connection() as conn:  # a row written by hand: the store itself creates the directory it is given
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", ("models_dir", str(never)))
check(paths.checkpoints_dir == comfy / "models" / "checkpoints" and paths.loras_dir == comfy / "models" / "loras" and paths.models_dir is None,
      "a stored directory that is not there is ignored: resolution never answers with a path that does not exist")

# ==========================================================================
print("\n-- environment and conventions come before the stored comfy_dir --")

root = project()
base = root.parent
chosen, stale = base / "chosen", base / "stale"
chosen.mkdir()
stale.mkdir()
stored = {"comfy_dir": str(stale)}


def at(root_, env=None, cwd=None, setting=None):
    values = setting or {}
    return WorkspacePaths(root_, settings_kv=lambda key, default: values.get(key, default), env=env or {}, cwd=cwd or root_)


check(at(root, setting=stored).comfy_dir == stale, "with nothing else, the stored comfy_dir is used")
check(at(root, {"COMFY_DIR": str(chosen)}, setting=stored).comfy_dir == chosen, "COMFY_DIR beats a stale stored value")
check(at(root, {"COMFY_DIR": str(base / "gone")}, setting=stored).comfy_dir == stale, "a COMFY_DIR that is not there is skipped")

(base / "ComfyUI").mkdir()
check(at(root, setting=stored).comfy_dir == base / "ComfyUI", "a ComfyUI folder beside the project is the original layout and beats the stored value")
(base / "ComfyUI").rmdir()

inside = base / "cwd"
(inside / "comfy").mkdir(parents=True)
check(at(root, cwd=inside, setting=stored).comfy_dir == inside, "running from a ComfyUI directory uses it")

check(at(root, setting={"comfy_dir": str(base / "gone")}).comfy_dir_or_none is None, "comfy_dir_or_none is None where comfy_dir raises")

# ==========================================================================
print("\n-- the interpreter --")

check(at(root).venv_python == "python", "nothing chosen and no venv: plain python")
interpreter = base / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
interpreter.parent.mkdir(parents=True)
interpreter.write_text("")
check(at(root).venv_python == str(interpreter), "a venv beside the project is found")
check(at(root, setting={"venv_python": "/stored/py"}).venv_python == "/stored/py", "a stored interpreter beats the convention")
check(at(root, {"VENV_PYTHON": "/env/py"}, setting={"venv_python": "/stored/py"}).venv_python == "/env/py", "and the environment beats the stored one")
check(at(root, {"VENV_PYTHON": "/gone/py"}).venv_python == "/gone/py", "a configured interpreter is never replaced by another: a stale one fails at spawn")

# ==========================================================================
print("\n-- .env fills what the environment leaves unset --")

root = project()
(root / ".env").write_text('# machine paths\n\nCOMFY_DIR="/from/dotenv"\nVENV_PYTHON=/dot/py\nCOMFY_DIR=/second\n  SPACED = value  \nno equals\n=orphan\n')
check(read_env_file(root / ".env") == {"COMFY_DIR": "/from/dotenv", "VENV_PYTHON": "/dot/py", "SPACED": "value"},
      f"comments, blanks and malformed lines are skipped, quotes stripped, the first of a repeated key wins ({read_env_file(root / '.env')})")
check(read_env_file(root / "missing.env") == {}, "no file is no variables")
environ = {"VENV_PYTHON": "/real/py"}
fill_environment(root / ".env", environ)
check(environ["VENV_PYTHON"] == "/real/py" and environ["COMFY_DIR"] == "/from/dotenv", "a variable that is already set wins over the file")
check(at(root, environ).venv_python == "/real/py", "and the paths read the merged environment")

# ==========================================================================
print("\n-- pinned directories --")

pinned = WorkspacePaths(root, dirs=WorkspaceDirs(comfy=elsewhere), env={}, cwd=root)
check(pinned.comfy_dir == elsewhere and pinned.checkpoints_dir == elsewhere / "models" / "checkpoints",
      "a pinned comfy directory is the one the model directories derive from")
check(pinned.run_dir(7) == root / "runs" / "run_7" and pinned.log_path(7).parent.is_dir(), "run artifacts live in <project>/runs/run_<id>, created on demand")

finish()
