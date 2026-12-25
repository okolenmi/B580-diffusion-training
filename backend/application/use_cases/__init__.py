"""Use cases -- one class per scenario, each with an ``execute``."""

from __future__ import annotations

from .apply_installation import (
    ApplyInstallation,
    InstallationState,
)
from .browse_assets import BrowseAssets
from .install_packages import (
    GetInstall,
    InstallJob,
    StartInstall,
)
from .inspect_environment import (
    DescribeRequirements,
    EnvironmentReport,
    InspectEnvironment,
    PackageState,
    TokenizerSetup,
)
from .delete_graph_executions import DeleteGraphExecutions
from .get_execution_log import GetExecutionLog
from .get_execution_metrics import GetExecutionMetrics
from .get_graph_execution import GetGraphExecution
from .get_settings import GetSettings
from .inspect_asset import InspectAsset
from .library_entries import APPS, GRAPHS, DeleteEntry, EntryKind, GetEntry, ListEntries
from .list_assets import ListAssets
from .list_graph_executions import ListGraphExecutions
from .make_asset_folder import MakeAssetFolder
from .node_diagnostics import NodeDiagnostics
from .node_shapes import GetNodeCatalog, ListImageLibraries, ListModelFiles, ResolveNode
from .reconcile_graph_executions import ReconcileGraphExecutions
from .sweep_execution_scratch import (
    SweepExecutionScratch,
    SweepExecutionScratchResult,
)
from .save_graph import SaveGraph
from .start_graph_execution import StartGraphExecution
from .rename_graph_execution import RenameGraphExecution
from .send_execution_action import ActionQueued, SendExecutionAction
from .stop_graph_execution import StopGraphExecution
from .subscribe_monitor import SubscribeMonitor
from .update_settings import UpdateSettings
from .upload_asset import UploadAsset
from .preview_graph_memory import PreviewGraphMemory
from .validate_graph import ValidateGraph

__all__ = [
    "ApplyInstallation",
    "BrowseAssets",
    "InstallJob",
    "StartInstall",
    "GetInstall",
    "DescribeRequirements",
    "EnvironmentReport",
    "InspectEnvironment",
    "PackageState",
    "TokenizerSetup",
    "InstallationState",
    "APPS",
    "GRAPHS",
    "EntryKind",
    "DeleteEntry",
    "GetEntry",
    "ListEntries",
    "DeleteGraphExecutions",
    "GetExecutionLog",
    "GetExecutionMetrics",
    "GetGraphExecution",
    "GetSettings",
    "InspectAsset",
    "ListAssets",
    "ListGraphExecutions",
    "MakeAssetFolder",
    "NodeDiagnostics",
    "GetNodeCatalog",
    "ResolveNode",
    "ListImageLibraries",
    "ListModelFiles",
    "ReconcileGraphExecutions",
    "SaveGraph",
    "SweepExecutionScratch",
    "SweepExecutionScratchResult",
    "StartGraphExecution",
    "RenameGraphExecution",
    "SendExecutionAction",
    "ActionQueued",
    "StopGraphExecution",
    "SubscribeMonitor",
    "UpdateSettings",
    "UploadAsset",
    "PreviewGraphMemory",
    "ValidateGraph",
]
