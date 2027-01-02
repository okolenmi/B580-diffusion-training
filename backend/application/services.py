"""ApplicationServices -- the wired-up use cases plus shared ports.

The composition root (``backend.bootstrap``) fills this frozen
aggregate and hands it to presentation; it is the *only* object the
web layer may reach for. Holding it in the application layer (rather
than in presentation) keeps the dependency direction honest: the web
layer depends on application, never the other way around.

Use cases are grouped by domain so the aggregate stays navigable as
it grows: ``settings``, ``assets``, ``libraries``, ``graphs``.

There is no ``runs`` group: training is started from the graph route
(``graphs``), so a training run is a graph execution like any other.
"""

from __future__ import annotations

from dataclasses import dataclass

from .event_publisher import EventPublisher
from .memory_admission import LedgerSource
from .ports.app_library import SavedApp
from .ports.artifact_store import ArtifactStore
from .ports.event_bus import EventBus
from .ports.graph_library import SavedGraph
from .use_cases.captioners import BuildCaptionGraph, DeleteCaptioner, ListCaptioners, SaveCaptioner
from .use_cases.apply_installation import ApplyInstallation
from .use_cases.browse_assets import BrowseAssets
from .use_cases.install_packages import GetInstall, StartInstall
from .use_cases.inspect_environment import DescribeRequirements, InspectEnvironment, TokenizerSetup
from .use_cases.journal import ReadJournal, WriteJournal
from .use_cases.library_entries import DeleteEntry, GetEntry, ListEntries
from .use_cases.save_app import SaveApp, SaveAppGraph, SaveAppValues
from .use_cases.graph_modules import DescribeGraphModules, ResolveBoard
from .use_cases.run_app import RunApp
from .use_cases.delete_graph_executions import DeleteGraphExecutions
from .use_cases.get_execution_log import GetExecutionLog
from .use_cases.get_execution_metrics import GetExecutionMetrics
from .use_cases.get_graph_execution import GetGraphExecution
from .use_cases.get_settings import GetSettings
from .use_cases.inspect_asset import InspectAsset
from .use_cases.list_assets import ListAssets
from .use_cases.list_graph_executions import ListGraphExecutions
from .use_cases.make_asset_folder import MakeAssetFolder
from .use_cases.node_diagnostics import NodeDiagnostics
from .use_cases.compare_pictures import CastVote, ComparePictures, FindPicture, ListPictureFolders
from .use_cases.image_libraries import (
    AddToSet, CreateLibrary, DeleteCache, DeleteLibrary, DeleteSet, DescribeScope, EditCaptions, EditChannel, ExportKohya, SetNoiseRanges, LibraryReport, ListChannels, ListImageShapes, ListImages, ListImports, LookUpImages,
    CheckLibrary, RepairLibrary,
    ListLibraries, ReadImage, RemoveImages, StartImport,
)
from .use_cases.node_shapes import GetNodeCatalog, ListImageLibraries, ListModelFiles, ResolveNode
from .use_cases.starters import BuildStarter, ListStarters
from .use_cases.reconcile_graph_executions import ReconcileGraphExecutions
from .use_cases.subscribe_monitor import SubscribeMonitor
from .use_cases.save_graph import SaveGraph
from .use_cases.start_graph_execution import StartGraphExecution
from .use_cases.rename_graph_execution import RenameGraphExecution
from .use_cases.send_execution_action import SendExecutionAction
from .use_cases.stop_graph_execution import StopGraphExecution
from .use_cases.update_settings import UpdateSettings
from .use_cases.upload_asset import UploadAsset
from .use_cases.list_devices import ListDevices
from .use_cases.preview_graph_memory import PreviewGraphMemory
from .use_cases.validate_graph import ValidateGraph


@dataclass(frozen=True, slots=True)
class SettingsServices:
    read: GetSettings
    update: UpdateSettings


@dataclass(frozen=True, slots=True)
class InstallerServices:
    """First-run setup: what the machine has, the environment to train in, and the model folder.

    Separate from Settings because it is a different capability: ``install`` runs pip and ``apply`` is refused once the
    installation is configured.
    """

    apply: ApplyInstallation
    manifest: DescribeRequirements
    #: Which of the project's packages an environment has; never writes.
    inspect: InspectEnvironment
    #: The graphics cards the system lists, for the first step. Not tied to any environment: torch may not exist yet.
    devices: ListDevices
    #: ``install_status`` reads the same job dict ``install`` writes, so a job can be polled.
    install: StartInstall
    install_status: GetInstall
    #: Vocabulary files for the prompt tokenizers, downloaded into the project's ``assets`` folder.
    tokenizers: TokenizerSetup


@dataclass(frozen=True, slots=True)
class CompareServices:
    """Pictures of several runs side by side."""

    folders: ListPictureFolders
    pictures: ComparePictures
    picture: FindPicture
    vote: CastVote


@dataclass(frozen=True, slots=True)
class AssetServices:
    list: ListAssets
    browse: BrowseAssets
    make_folder: MakeAssetFolder
    upload: UploadAsset
    inspect: InspectAsset


@dataclass(frozen=True, slots=True)
class LibraryServices:
    """Image libraries: what the Datasets page does with them."""

    list: ListLibraries
    create: CreateLibrary
    delete: DeleteLibrary
    images: ListImages
    image_shapes: ListImageShapes
    image_lookup: LookUpImages
    report: LibraryReport
    check: CheckLibrary
    repair: RepairLibrary
    describe_scope: DescribeScope
    export_kohya: ExportKohya
    read_image: ReadImage
    edit_captions: EditCaptions
    edit_channel: EditChannel
    channels: ListChannels
    set_ranges: SetNoiseRanges
    remove_images: RemoveImages
    add_to_set: AddToSet
    delete_set: DeleteSet
    delete_cache: DeleteCache
    start_import: StartImport
    imports: ListImports


@dataclass(frozen=True, slots=True)
class GraphServices:
    """Node-graph catalog, validation, execution, history, library (M4)."""

    #: The editor's read side over the new node tree (contracts catalog.md and resolve.md).
    node_catalog: GetNodeCatalog
    resolve_node: ResolveNode
    model_files: ListModelFiles
    image_libraries: ListImageLibraries
    list_starters: ListStarters
    build_starter: BuildStarter
    diagnostics: NodeDiagnostics
    validate: ValidateGraph
    #: What a run of this graph would need, before it runs.
    preview_memory: PreviewGraphMemory
    start_execution: StartGraphExecution
    list_executions: ListGraphExecutions
    get_execution: GetGraphExecution
    #: What a run (live or finished) reported to its monitors: the curves of a past run.
    execution_metrics: GetExecutionMetrics
    #: What a run's process printed (kept for runs that failed or were stopped).
    execution_log: GetExecutionLog
    stop_execution: StopGraphExecution
    #: A page asks a node of a live run to act (Save now); delivered through the run's command inbox.
    send_action: SendExecutionAction
    rename_execution: RenameGraphExecution
    delete_executions: DeleteGraphExecutions
    reconcile_executions: ReconcileGraphExecutions
    save_graph: SaveGraph
    get_graph: GetEntry[SavedGraph]
    list_graphs: ListEntries[SavedGraph]
    delete_graph: DeleteEntry[SavedGraph]


@dataclass(frozen=True, slots=True)
class AppServices:
    """Apps (published, frozen pages over a graph) and what a board can bind to. Separate from ``GraphServices`` so the app feature
    lands -- and can be removed -- without touching it."""

    #: What a graph offers a board: per-node fields + live displays, plus the graph's own modules.
    describe: DescribeGraphModules
    #: Does a (possibly unsaved) board still bind to its graph, card by card.
    resolve: ResolveBoard
    save: SaveApp
    get: GetEntry[SavedApp]
    list: ListEntries[SavedApp]
    delete: DeleteEntry[SavedApp]
    save_graph: SaveAppGraph
    save_values: SaveAppValues
    run: RunApp


@dataclass(frozen=True, slots=True)
class MonitorServices:
    """Live node telemetry (the monitor page's data path, M6).

    A group of its own rather than a raw port on the aggregate: an endpoint
    reaching for the bus directly would leave the one member of the
    aggregate that is not behind a use case.
    """

    subscribe: SubscribeMonitor


@dataclass(frozen=True, slots=True)
class JournalServices:
    """What the server and the pages told the person (the console of every page)."""

    read: ReadJournal
    write: WriteJournal


@dataclass(frozen=True, slots=True)
class CaptionerServices:
    """The saved captioners and the run that uses them."""

    list: ListCaptioners
    save: SaveCaptioner
    delete: DeleteCaptioner
    graph: BuildCaptionGraph


@dataclass(frozen=True, slots=True)
class ApplicationServices:
    # settings / assets domains (M3)
    settings: SettingsServices
    installer: InstallerServices
    assets: AssetServices
    # graph domain (M4)
    graphs: GraphServices
    libraries: LibraryServices
    captioners: CaptionerServices
    compare: CompareServices
    # monitor telemetry (M6)
    monitor: MonitorServices
    # shared: the publisher every writer drains its aggregate's events
    # through, and the bus underneath it for the SSE
    # bridge -- a transport concern, not a use case one.
    events: EventPublisher
    event_bus: EventBus
    # The container's admission ledger source: called, not
    # held, so the ledger can be built on first use (the device total
    # may only become known after the installer has run). Answers None
    # while the total is unknown -- and then every start refuses
    # explicitly. Exposed on the aggregate so `/health` can show the
    # snapshot (holders, free) without reaching into a use case.
    memory_ledger: LedgerSource
    # Apps. Last, with a default, so every container built before apps existed stays valid; the apps and boards routers answer 503
    # ``apps_unavailable`` while this is None.
    apps: AppServices | None = None
    # The pictures nodes leave for pages. None answers every artifact request with 404.
    artifacts: ArtifactStore | None = None
    # The journal behind the consoles; the routes answer 503 ``journal_unavailable`` while this is None.
    journal: JournalServices | None = None
