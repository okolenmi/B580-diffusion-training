"""Graph core: node contract, document, validation, runtime, events and settings.

Pure Python; no torch. The server imports this package, so it must stay light.
"""

from .addon_edit import apply_set, available, configure, disable, enable, load_set, remove
from .addons import EVENTS_SLOT, Addon, AddonError, AddonSet, AddonSlot, AddonSpec, HostContext
from .commands import ActionDispatcher
from .catalog import CATALOG_FORMAT, build_catalog, node_info
from .document import FORMAT, Edge, GraphDoc, GraphFormatError, NodeSpec, new_uid, parse
from .element import GraphElement
from .events import (CheckpointDue, EpochEnding, EpochStarted, EventContext, EventHub, EventType, MemoryPressure,
                     PromptsChanged, RunOpening, RunStarted, RunStopped, SaveRequested, StepFinished, StopRequested)
from .modules import ActionModule, DisplayModule, Series
from .inputs import Inputs
from .node import COMPLETE, Completion, Environment, ExecutionContext, Node, Resolution
from .ports import DynamicShape, EventIn, EventOut, Group, Port, is_field
from .registry import NodeRegistry
from .resolve import diagnose_node, resolve_node
from .runtime import GraphRunner, NodeResult, RunOutcome
from .settings import CORE_SETTINGS, SettingSpec, Settings, SettingsRegistry
from .validate import Issue, Validation, validate

__all__ = [name for name in dir() if not name.startswith("_")]
