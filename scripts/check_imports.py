"""Import-boundary check for the trainer tree (``accept data engine families graph lab nodes perf starters tests`` plus
``console.py`` and ``run.py`` at the repository root) and for the backend's own layers.

    python scripts/check_imports.py            # exit 1 on any violation
    python scripts/check_imports.py --list     # print the layer table

Rules come from docs/developing.md. Each file belongs to one layer, decided by its path; a layer may
import only the layers listed for it, and a *pure* layer may import nothing outside the standard library. Inside one
top-level package imports are relative; between packages they are absolute. A relative import that climbs out of its
package is refused, and so is an import of the backend, the old trees or the root helpers the backend uses.

The backend (tests excluded) is checked against ``BACKEND_LAYERS``: ``domain`` imports no other layer, ``application`` only ``domain``,
``infrastructure`` and ``presentation`` both only ``domain`` and ``application`` (never each other), and only ``wiring``, ``bootstrap``
and ``cli`` put the concrete layers together. Below ``infrastructure`` the trainer tree is reachable only through its pure packages.

ComfyUI has top-level modules whose names ours share (``nodes.py``, ``utils``, ``server``, ...). Production code never imports
ComfyUI: only the two scripts that run as separate processes do, and each must take the repository root off ``sys.path``
before putting ComfyUI first. Both rules are checked here.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("accept", "background", "data", "diffusion", "engine", "families", "graph", "hardware", "lab", "nodes", "perf", "research", "starters", "storage", "tests")
MODULES = ("console", "run")
NOT_OURS = {"backend", "frontend", "scripts", "paths"}
#: The only files that import ComfyUI, and what they must do to keep our folders from shadowing it.
COMFY_SCRIPTS = {"accept/comfy_forward.py", "accept/comfy_render.py"}
COMFY_GUARD = "os.path.dirname(here)"

# layer -> (allowed internal layers, pure?)
LAYERS: dict[str, tuple[set[str], bool]] = {
    "background": ({"background"}, True),  # timer threads: the bottom of the tree, standard library only
    "storage": ({"storage"}, True),  # files, fingerprints and the plain values everything shares: the bottom of the tree, standard library only
    "storage.tensors": ({"storage", "storage.tensors"}, False),
    "hardware": ({"hardware"}, False),  # the card and its environment: the bottom of the tree for everything that touches a device
    "diffusion": ({"diffusion"}, False),  # schedules and objectives: the mathematics training and sampling share
    "graph": ({"graph"}, True),
    "families.api": ({"families.api", "graph"}, True),
    "families.registry": ({"families.api", "families.registry", "graph"}, True),
    "families.general": ({"families.api", "families.general", "graph", "diffusion"}, False),
    "families.<name>": ({"families.api", "families.general", "families.<own>", "graph", "diffusion"}, False),
    "data": ({"data", "graph", "families.api", "families.registry"}, False),
    "engine": ({"engine", "graph", "families.api", "families.registry", "data", "diffusion"}, False),
    "perf": ({"perf", "graph", "diffusion", "families.api", "families.registry", "families.general", "data", "engine"}, False),
    "accept": ({"accept", "perf", "graph", "diffusion", "families.<name>", "families.api", "families.registry", "families.general", "data", "engine"}, False),
    "research": ({"research", "graph", "families.api", "families.registry", "data", "engine", "diffusion"}, False),  # experiments: the product does not depend on them, except through nodes/research
    "lab": ({"lab", "accept", "perf", "graph", "diffusion", "families.<name>", "families.api", "families.registry", "families.general", "data", "engine"}, False),
    "nodes": ({"nodes", "perf", "research", "graph", "families.api", "families.registry", "data", "engine"}, False),
    "starters": ({"starters", "graph"}, True),  # graphs are written with class names, so no node module is imported
    "tests": (set(), False),  # may import anything in the trainer tree
}
# Every layer may use the bottom packages ``storage`` and ``background``; the layers that may use torch may also use ``storage.tensors``.
for _name, (_allowed, _pure) in LAYERS.items():
    if _name not in {"background", "storage", "storage.tensors", "tests"}:
        _allowed.update(("background", "storage"))
        if not _pure:
            _allowed.update(("storage.tensors", "hardware"))

#: Backend layer -> the backend layers it may import besides itself.
BACKEND_LAYERS: dict[str, set[str]] = {
    "domain": set(),
    "application": {"domain"},
    "infrastructure": {"domain", "application"},
    "presentation": {"domain", "application"},
    "wiring": {"domain", "application", "infrastructure", "presentation"},
    "bootstrap": {"domain", "application", "infrastructure", "presentation", "wiring"},
    "cli": {"domain", "application", "infrastructure", "presentation", "wiring", "bootstrap"},
}
#: Backend modules at the package root, and the layers that may import them. ``domain`` and ``application`` need none of them.
BACKEND_ROOT: dict[str, set[str]] = {
    "json_safe": {"infrastructure", "presentation", "wiring", "bootstrap", "cli"},
    "python_floor": {"infrastructure", "wiring", "bootstrap", "cli"},
    "first_run": {"infrastructure", "wiring", "bootstrap", "cli"},
    "__version__": {"presentation", "wiring", "bootstrap", "cli"},
    "config": {"wiring", "bootstrap", "cli"},
}
#: Trainer layers that the backend layers below ``infrastructure`` may name: the ones that import no torch.
BACKEND_PURE_TRAINER = ("graph", "families.api", "families.registry", "storage", "background")


def layer_of_parts(parts: tuple[str, ...]) -> tuple[str, str | None] | None:
    """(layer, family name or None) for module parts starting at the top-level package, or None when not a layered package."""
    if not parts:
        return None
    top = parts[0]
    if top == "families":
        if len(parts) < 2:
            return None
        if parts[1] in {"api", "general", "registry"}:
            return f"families.{parts[1]}", None
        return "families.<name>", parts[1]
    if top == "storage":
        return ("storage.tensors" if len(parts) > 1 and parts[1] == "tensors" else "storage"), None
    if top in LAYERS:
        return top, None
    return None


def layer_of(path: Path) -> tuple[str, str | None] | None:
    return layer_of_parts(path.relative_to(ROOT).with_suffix("").parts)


def resolve_relative(src: Path, level: int, module: str | None) -> tuple[str, ...]:
    base = list(src.relative_to(ROOT).with_suffix("").parts)
    base = base[:-1]
    if level - 1 > len(base) - 1:
        return ("..",)  # leaves the top-level package
    base = base[: len(base) - (level - 1)]
    return tuple(base + (module.split(".") if module else []))


def imports_of(path: Path):
    """(line, relative?, module parts) for every import; ``from . import x`` yields the submodule ``x``."""
    tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, False, tuple(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = resolve_relative(path, node.level, module)
                if not module and parts != ("..",):
                    for alias in node.names:
                        yield node.lineno, True, parts + (alias.name,)
                else:
                    yield node.lineno, True, parts
            else:
                yield node.lineno, False, tuple(module.split("."))


def check_file(path: Path) -> list[str]:
    info = layer_of(path)
    if info is None:
        return []
    layer, family = info
    allowed, pure = LAYERS[layer]
    problems: list[str] = []
    rel = path.relative_to(ROOT)
    for lineno, relative, parts in imports_of(path):
        if parts and parts[0] == "..":
            problems.append(f"{rel}:{lineno}: relative import leaves its package; import the other package by its name")
            continue
        top = parts[0]
        if top in NOT_OURS:
            problems.append(f"{rel}:{lineno}: imports {top}, which the trainer tree must not depend on")
            continue
        if top == "comfy" and rel.as_posix() not in COMFY_SCRIPTS:
            problems.append(f"{rel}:{lineno}: imports ComfyUI; only {', '.join(sorted(COMFY_SCRIPTS))} may")
            continue
        target = layer_of_parts(parts)
        if target is None:
            if pure and not relative and top not in sys.stdlib_module_names and top != "__future__" and top not in MODULES:
                problems.append(f"{rel}:{lineno}: pure layer {layer} imports non-stdlib module {top}")
            continue
        t_layer, t_family = target
        if layer == "tests" or (t_layer == layer and (layer != "families.<name>" or t_family == family)):
            continue
        if relative and t_layer != layer:
            continue  # a relative import cannot reach another package; the case above caught the climb
        ok = t_layer in allowed or (t_layer == "families.<name>" and "families.<own>" in allowed and t_family == family)
        if not ok:
            label = f"{t_layer}" + (f" ({t_family})" if t_family else "")
            problems.append(f"{rel}:{lineno}: layer {layer} may not import {label}")
    return problems


def backend_layer_of(parts: tuple[str, ...]) -> str | None:
    """The backend layer of module parts like ``("backend", "application", "x")``; a root module such as ``config`` is its own name."""
    if len(parts) < 2 or parts[0] != "backend":
        return None
    return parts[1]


def check_backend_file(path: Path) -> list[str]:
    rel = path.relative_to(ROOT)
    layer = backend_layer_of(rel.with_suffix("").parts)
    if layer not in BACKEND_LAYERS:
        return []  # a root module: only its own importers are constrained
    allowed = BACKEND_LAYERS[layer]
    problems: list[str] = []
    for lineno, _relative, parts in imports_of(path):
        if parts and parts[0] == "..":
            problems.append(f"{rel}:{lineno}: relative import leaves its package; import the other package by its name")
        elif parts[0] == "backend":
            target = backend_layer_of(parts) if len(parts) > 1 else None
            if target is None:
                continue
            if target in BACKEND_LAYERS:
                if target != layer and target not in allowed:
                    problems.append(f"{rel}:{lineno}: backend layer {layer} may not import {target}")
            elif target in BACKEND_ROOT and layer not in BACKEND_ROOT[target]:
                problems.append(f"{rel}:{lineno}: backend layer {layer} may not import backend.{target}")
        elif layer in {"domain", "application", "presentation"} and _is_trainer(parts) and not _is_pure_trainer(parts):
            problems.append(f"{rel}:{lineno}: backend layer {layer} imports {'.'.join(parts[:2])}; only {', '.join(_pure_names())} are reachable here")
    return problems


def _is_trainer(parts: tuple[str, ...]) -> bool:
    return layer_of_parts(parts) is not None or parts[0] in MODULES or parts[0] == "paths"


def _is_pure_trainer(parts: tuple[str, ...]) -> bool:
    target = layer_of_parts(parts)
    return target is not None and target[0] in BACKEND_PURE_TRAINER


def _pure_names() -> list[str]:
    return list(BACKEND_PURE_TRAINER)


def check_comfy_guard() -> list[str]:
    problems = []
    for name in sorted(COMFY_SCRIPTS):
        path = ROOT / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif COMFY_GUARD not in path.read_text(encoding="utf8"):
            problems.append(f"{name}: must take the repository root off sys.path ({COMFY_GUARD}) before ComfyUI goes first")
    return problems


def tracked_files() -> list[Path]:
    files = [ROOT / f"{m}.py" for m in MODULES if (ROOT / f"{m}.py").exists()]
    for package in PACKAGES:
        files += (p for p in (ROOT / package).rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(files)


def backend_files() -> list[Path]:
    return sorted(p for p in (ROOT / "backend").rglob("*.py") if "__pycache__" not in p.parts and "tests" not in p.parts)


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for name, (allowed, pure) in LAYERS.items():
            print(f"{name:20} pure={pure!s:5} may import: {', '.join(sorted(allowed)) or 'anything in the trainer tree'}")
        for name, allowed in BACKEND_LAYERS.items():
            print(f"backend.{name:12} may import backend: {', '.join(sorted(allowed)) or 'nothing'}")
        return 0
    files = tracked_files()
    problems: list[str] = []
    for path in files:
        problems.extend(check_file(path))
    backend = backend_files()
    for path in backend:
        problems.extend(check_backend_file(path))
    problems.extend(check_comfy_guard())
    files = files + backend
    for line in problems:
        print(line)
    print(f"check_imports: {len(files)} files, {len(problems)} violation(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
