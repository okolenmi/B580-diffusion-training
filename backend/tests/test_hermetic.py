"""The backend suite is hermetic: no test depends on the developer's own ComfyUI install.

`support` points the process at a throwaway ComfyUI at import time; these checks stop that being undone quietly.

Run directly: python backend/tests/test_hermetic.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.infrastructure.stores.workspace import WorkspacePaths
from backend.tests import support
from backend.tests.support import check, finish


def main() -> None:
    root = Path(tempfile.mkdtemp(prefix="hermetic-test-"))
    if os.environ.get("BACKEND_TESTS_REAL_COMFY") == "1":
        check(support.TEMP_COMFY_DIR is None, "BACKEND_TESTS_REAL_COMFY=1 opts out, and the opt-out is visible as TEMP_COMFY_DIR being None")
    else:
        check(support.TEMP_COMFY_DIR is not None and support.TEMP_COMFY_DIR.is_dir(), f"support points this process at a throwaway ComfyUI ({support.TEMP_COMFY_DIR})")
        check(os.environ.get("COMFY_DIR") == str(support.TEMP_COMFY_DIR), "and sets COMFY_DIR, so a spawned child inherits it too")
        check("models" in {q.name for q in support.TEMP_COMFY_DIR.iterdir()}, "and creates the models/ tree, so a fixture has somewhere that is not the developer's")
        check(WorkspacePaths(root, env=os.environ, cwd=root).comfy_dir == support.TEMP_COMFY_DIR, "and the paths resolve to it rather than to a real install")
    finish()


if __name__ == "__main__":
    main()
