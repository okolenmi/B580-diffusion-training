"""What every response model shares."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class WireModel(BaseModel):
    """A response body read off an application object by field name (``model_validate``). Only the declared fields go on the wire, so a
    change to that object never silently reshapes a response; a field it loses fails loudly."""

    model_config = ConfigDict(from_attributes=True)


class DeletedOut(BaseModel):
    deleted: bool


__all__ = ["WireModel", "DeletedOut"]
