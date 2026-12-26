"""Asset catalog and browsing."""

from __future__ import annotations

from pydantic import computed_field

from .base import WireModel


class AssetOptionOut(WireModel):
    value: str
    label: str


class AssetCatalogOut(WireModel):
    kind: str
    base_dir: str
    options: list[AssetOptionOut]
    upload_supported: bool
    browse_supported: bool

    @computed_field  # type: ignore[prop-decorator]  # mypy does not follow pydantic's decorator
    @property
    def files(self) -> list[str]:
        return [option.value for option in self.options]


class AssetBrowseOut(WireModel):
    kind: str
    path: str
    folders: list[str]
    files: list[str]


class AssetPathOut(WireModel):
    """Where a write landed (absolute path) for the client that sent
    a relative one."""

    kind: str
    relative_path: str
    path: str


__all__ = ["AssetOptionOut", "AssetCatalogOut", "AssetBrowseOut", "AssetPathOut"]
