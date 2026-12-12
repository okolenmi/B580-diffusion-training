"""ContractNodeCatalog -- the NodeCatalog port over ``graph``.

The catalog document is built once and kept until a refresh: it is static for a given set of node
packages. A resolve is answered per call, with the machine's model folders as the environment so that
a node that reads a file header (Load Model) sees the same files the run will.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

from ...application.errors import NodeClassNotFoundError
from ...application.ports.node_catalog import NodeCatalog
from . import tree



def model_folders(checkpoints: Path, loras: Path) -> dict[str, list[Path]]:
    """ComfyUI's layout: the other model folders sit beside ``checkpoints``."""
    return {"checkpoints": [checkpoints], "loras": [loras], **tree.comfy_folders(checkpoints.parent)}


def model_environment(checkpoints: Path, loras: Path, datasets: Path | None = None, artifacts: Path | None = None) -> tree.Environment:
    """The machine as a node sees it: the model folders and, when given, the datasets and artifacts folders."""
    services: dict = {"models": tree.ModelLibrary(model_folders(checkpoints, loras))}
    if datasets is not None:
        services["datasets"] = tree.DatasetStore(datasets)
    if artifacts is not None:
        services["artifacts"] = tree.ArtifactFolder(artifacts)
    return tree.Environment(services=services)


def process_environment(environ: Mapping[str, str] | None = None) -> tree.Environment:
    """The environment a graph child builds from the folders its parent passed in its own environment variables."""
    environ = os.environ if environ is None else environ
    checkpoints, loras = environ.get("CHECKPOINTS_DIR"), environ.get("LORAS_DIR")
    if not checkpoints or not loras:
        return tree.Environment()
    datasets, artifacts = environ.get("DATASETS_DIR"), environ.get("ARTIFACTS_DIR")
    return model_environment(Path(checkpoints), Path(loras), Path(datasets) if datasets else None, Path(artifacts) if artifacts else None)


class ContractNodeCatalog(NodeCatalog):
    def __init__(self, registry: object | None = None,
                 environment: Callable[[], tree.Environment] | None = None) -> None:
        self._registry = registry or tree.NodeRegistry.default()
        self._environment = environment or tree.Environment
        self._lock = threading.Lock()
        self._document: dict | None = None

    @property
    def registry(self) -> object:
        """The one registry the run, the catalog and the fingerprint share: a single discovery cache."""
        return self._registry

    def catalog(self, *, refresh: bool = False) -> dict:
        with self._lock:
            if refresh:
                self._registry.reload()
                self._document = None
            if self._document is None:
                self._document = tree.build_catalog(self._registry, families=tree.list_families())
            return self._document

    def resolve(self, class_name: str, params: dict, settings: dict, wired: dict | None = None) -> dict:  # noqa: ARG002 -- the contract carries settings; a shape does not read them yet
        classes, _ = self._registry.load()
        if class_name not in classes:
            raise NodeClassNotFoundError(f"unknown node class {class_name!r}")
        return tree.resolve_node(self._registry, class_name, params, self._environment(), wired)

    def model_files(self, scope: str) -> list[str]:
        models = self._environment().services.get("models")
        return models.list_files(scope) if models is not None else []

    def image_libraries(self) -> list[str]:
        store = self._environment().services.get("datasets")
        return store.names() if store is not None else []

    def diagnostics(self, class_name: str, params: dict) -> dict[str, list[str]]:
        classes, _ = self._registry.load()
        if class_name not in classes:
            raise NodeClassNotFoundError(f"unknown node class {class_name!r}")
        return tree.diagnose_node(self._registry, class_name, params, self._environment())
