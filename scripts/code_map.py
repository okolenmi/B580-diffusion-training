"""Map of the Python source tree for finding objects that do the same job in different ways.

    python scripts/code_map.py size    [PATH ...]            lines and files per module
    python scripts/code_map.py layers  [--depth N]           dependency depth per module, import cycles
    python scripts/code_map.py similar [PATH ...]            classes with one method vocabulary and no common base
    python scripts/code_map.py clones  [PATH ...]            function bodies that are equal after renaming variables
    python scripts/code_map.py idioms  [PATH ...]            the same low-level job written out by hand in several files

Every command takes path prefixes (``engine/step``, ``families/``) so that one region can be examined alone. Tests, scripts, the archive and
the frontend are not read. ``layers`` needs ``grimp`` and ``networkx`` (``requirements-dev.txt``); the other commands use the standard library.
"""

from __future__ import annotations

from typing import override
import argparse
import ast
import collections
import copy
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIPPED_DIRS = {"archive", "tests", "scripts", ".git", "frontend", "lab-out", "output", "docs"}


class SourceTree:
    """The Python files under a set of path prefixes, with the rules for what counts as source."""

    def __init__(self, prefixes: list[str] | None = None) -> None:
        self.prefixes = tuple(prefixes or [])

    def paths(self) -> Iterator[Path]:
        """Relative paths of the source files, sorted."""
        for path in sorted(ROOT.rglob("*.py")):
            rel = path.relative_to(ROOT)
            if rel.parts[0] in SKIPPED_DIRS or "tests" in rel.parts or "__pycache__" in rel.parts:
                continue
            if self.prefixes and not rel.as_posix().startswith(self.prefixes):
                continue
            yield rel

    def modules(self) -> Iterator[tuple[str, ast.Module, str]]:
        """(module name, parsed tree, relative path) for every file that parses."""
        for rel in self.paths():
            try:
                tree = ast.parse((ROOT / rel).read_text(errors="ignore"))
            except SyntaxError:
                continue
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            yield ".".join(parts), tree, rel.as_posix()

    @staticmethod
    def code_lines(rel: Path) -> int:
        lines = (ROOT / rel).read_text(errors="ignore").splitlines()
        return sum(1 for line in lines if line.strip() and not line.strip().startswith("#"))


# -- size ---------------------------------------------------------------------------------------------------------------

def command_size(args: argparse.Namespace) -> None:
    lines: collections.Counter[str] = collections.Counter()
    files: collections.Counter[str] = collections.Counter()
    for rel in SourceTree(args.paths).paths():
        key = ".".join(rel.with_suffix("").parts[: args.depth])
        lines[key] += SourceTree.code_lines(rel)
        files[key] += 1
    for key in sorted(lines):
        print(f"{lines[key]:6d} {files[key]:3d} files  {key}")
    print(f"{sum(lines.values()):6d} {sum(files.values()):3d} files  total")


# -- layers -------------------------------------------------------------------------------------------------------------

class LayerMap:
    """Dependency depth of every module group: 0 imports nothing of ours, n imports something of depth n-1."""

    def __init__(self, depth: int) -> None:
        self.depth = depth

    def _group(self, module: str) -> str:
        return ".".join(module.split(".")[: self.depth])

    def build(self) -> list[tuple[int, str, bool]]:
        import grimp
        import networkx

        sys.path.insert(0, str(ROOT))
        tops = sorted({rel.parts[0] for rel in SourceTree().paths() if len(rel.parts) > 1})
        graph = grimp.build_graph(*tops, include_external_packages=False)
        edges = networkx.DiGraph()
        for module in graph.modules:
            edges.add_node(self._group(module))
            for imported in graph.find_modules_directly_imported_by(module):
                if self._group(imported) != self._group(module):
                    edges.add_edge(self._group(module), self._group(imported))
        condensed = networkx.condensation(edges)
        depth: dict[int, int] = {}
        for node in reversed(list(networkx.topological_sort(condensed))):
            below = [depth[s] for s in condensed.successors(node)]
            depth[node] = 1 + max(below) if below else 0
        rows = []
        for node, data in condensed.nodes(data=True):
            rows.extend((depth[node], member, len(data["members"]) > 1) for member in data["members"])
        return sorted(rows)


def command_layers(args: argparse.Namespace) -> None:
    for depth, group, in_cycle in LayerMap(args.depth).build():
        print(f"{depth:3d}  {group}{'   (import cycle)' if in_cycle else ''}")


# -- similar classes ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ClassInfo:
    module: str
    name: str
    bases: tuple[str, ...]
    methods: frozenset[str]
    lines: int
    path: str

    @property
    def label(self) -> str:
        return f"{self.module}.{self.name} ({self.lines} lines)"


PLUMBING_METHODS = {"__init__", "__repr__", "__str__", "__eq__", "__hash__", "__len__", "__iter__", "__enter__", "__exit__",
                    "__post_init__", "__call__", "__getitem__", "__contains__"}
NEUTRAL_BASES = {"object", "ABC", "Protocol"}


def classes_of(tree: ast.Module, module: str, path: str) -> Iterator[ClassInfo]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = {f.name for f in node.body if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)}
            yield ClassInfo(module, node.name, tuple(ast.unparse(b) for b in node.bases), frozenset(methods - PLUMBING_METHODS),
                            (node.end_lineno or node.lineno) - node.lineno + 1, path)


def related(a: ClassInfo, b: ClassInfo) -> bool:
    if a.name in b.bases or b.name in a.bases:
        return True
    return bool((set(a.bases) & set(b.bases)) - NEUTRAL_BASES)


def command_similar(args: argparse.Namespace) -> None:
    pool = [c for module, tree, path in SourceTree(args.paths).modules() for c in classes_of(tree, module, path) if len(c.methods) >= 3]
    pairs = []
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            shared = a.methods & b.methods
            if len(shared) >= 3 and not related(a, b) and len(shared) / len(a.methods | b.methods) >= args.threshold:
                pairs.append((len(shared) / len(a.methods | b.methods), a, b, shared))
    for score, a, b, shared in sorted(pairs, key=lambda p: -p[0]):
        print(f"{score:.2f}  {a.label}  <>  {b.label}  shared={sorted(shared)}")


# -- clones -------------------------------------------------------------------------------------------------------------

class Anonymiser(ast.NodeTransformer):
    """Replaces names, arguments and (optionally) constants so that only the structure of a function is left."""

    def __init__(self, keep_constants: bool) -> None:
        self.keep_constants = keep_constants

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    @override
    def visit_arg(self, node: ast.arg) -> ast.AST:
        return ast.arg(arg="_", annotation=None)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        return node if self.keep_constants else ast.copy_location(ast.Constant(value=type(node.value).__name__), node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name, node.decorator_list, node.returns = "_", [], None
        first = node.body[0] if node.body else None
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
        self.generic_visit(node)
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def command_clones(args: argparse.Namespace) -> None:
    groups: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    for _module, tree, path in SourceTree(args.paths).modules():
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or sum(1 for _ in ast.walk(node)) < args.min_nodes:
                continue
            key = ast.dump(Anonymiser(not args.any_constants).visit(copy.deepcopy(node)))
            groups[key].append(((node.end_lineno or node.lineno) - node.lineno + 1, f"{path}:{node.name}@{node.lineno}"))
    found = [sorted(v) for v in groups.values() if len(v) >= 2]
    for group in sorted(found, key=lambda g: -g[0][0] * len(g)):
        print(f"{group[0][0]} lines x{len(group)}: " + "; ".join(label for _, label in group))
    print(f"{len(found)} clone groups")


# -- idioms -------------------------------------------------------------------------------------------------------------

IDIOMS = {
    "atomic replace": r"os\.replace\(|\.replace\(\s*(tmp|temp|part)",
    "thread": r"threading\.Thread\(",
    "json read": r"json\.loads?\(.*(read_text|open|\.read\()",
    "json write": r"json\.dump\(|write_text\(json\.dumps",
    "sha256": r"hashlib\.sha256",
    "safetensors": r"save_file\(|load_file\(|safe_open\(",
    "temp name": r"\.tmp['\"]|with_suffix\(.*tmp|NamedTemporaryFile|mkstemp",
    "stopwatch": r"time\.(monotonic|perf_counter)\(",
    "table writer": r"def _?(md_?table|markdown|table)\b",
    "statistics helper": r"def _?(median|percentile|quantile|mean)\b",
}


def command_idioms(args: argparse.Namespace) -> None:
    found: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    for rel in SourceTree(args.paths).paths():
        text = (ROOT / rel).read_text(errors="ignore")
        for name, pattern in IDIOMS.items():
            count = len(re.findall(pattern, text))
            if count:
                found[name].append((count, rel.as_posix()))
    for name, hits in found.items():
        print(f"## {name}: {sum(c for c, _ in hits)} in {len(hits)} files")
        for count, path in sorted(hits, reverse=True)[: args.top]:
            print(f"   {count:3d} {path}")


# -- command line ---------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, run, **options) -> argparse.ArgumentParser:
        sub = commands.add_parser(name)
        sub.set_defaults(run=run)
        if name != "layers":
            sub.add_argument("paths", nargs="*", help="path prefixes to examine, for example engine/step")
        for flag, default in options.items():
            sub.add_argument("--" + flag.replace("_", "-"), type=type(default), default=default)
        return sub

    add("size", command_size, depth=2)
    add("layers", command_layers, depth=3)
    add("similar", command_similar, threshold=0.6)
    sub = add("clones", command_clones, min_nodes=45)
    sub.add_argument("--any-constants", action="store_true", help="also match bodies that differ only in their constants")
    add("idioms", command_idioms, top=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
