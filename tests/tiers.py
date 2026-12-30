"""Which test belongs to which tier, so that the run you do after every change is the one that can tell you about trouble in a part you did not touch.

``guard``       fast and wide: what breaks when something far away changes (graph contract, node surface, saving, data contract, memory contract, the server's API and
                its wire contracts, the page code that talks to the graph). Run it after any change; it takes about a minute and a half.
``acceptance``  slow and wide: whole systems end to end (training steps, the starter graphs from dataset to file, generation, restart, child processes, the browser).
                Run it before a commit that touches the engine, the graph runner or the server's run handling.
``scoped``      one feature's own arithmetic and edge cases. They protect the feature while it is being written and help little afterwards, so they are kept like an
                archive: run one when you change that feature (``python run_tests.py --all trainer -- hex``), and delete it when it stops teaching anything.

A new test file must be listed here; ``run_tests.py`` refuses to run while one is missing or listed twice.
"""

from __future__ import annotations

TRAINER = {
    "guard": ("check_graph_core", "check_addons", "check_node_surface", "check_savable", "check_storage", "check_background", "check_data", "check_dataset_health", "check_memory", "check_caches"),
    "acceptance": ("check_engine", "check_pipeline", "check_anima_pipeline", "check_generate", "check_samples", "check_resume", "check_card"),
    "scoped": ("check_accept", "check_adapters", "check_anima", "check_detection", "check_distill", "check_families_torch", "check_hex", "check_lab", "check_optim", "check_perf", "check_preview", "check_ranges",
               "check_regions", "check_scores", "check_sdxl", "check_sheets", "check_sixbit", "check_taggers", "check_vlm"),
}

BACKEND = {
    "guard": ("test_server_imports", "test_api", "test_api_graphs", "test_api_libraries", "test_api_compare", "test_node_catalog", "test_error_contract", "test_event_contract", "test_graph_runtime",
              "test_pages", "test_declared_dependencies", "test_hermetic", "test_apps"),
    "acceptance": ("test_graph_execution", "test_graph_task_gateway", "test_graph_adoption", "test_memory_wiring", "test_parallel_runs", "test_api_monitor", "test_graph_event_stream"),
    "scoped": ("test_assets", "test_bootstrap", "test_child_stopper", "test_run_device", "test_environment_port", "test_event_bus", "test_event_replay", "test_execution_metrics",
               "test_graph_memory_preview", "test_graph_peak_source", "test_host_ram", "test_installer", "test_journal", "test_json_safe", "test_subscriber_buffer", "test_memory_fingerprint",
               "test_config_defaults", "test_memory_floor", "test_memory_ledger", "test_memory_peak_store", "test_memory_settings", "test_process_identity", "test_property_boundaries", "test_settings", "test_standby", "test_system_cards",
               "test_value_objects", "test_workspace_paths"),
}

FRONTEND = {
    "guard": ("graph_doc", "graph_shapes", "graph_app_session", "graph_runs", "graph_node_run", "graph_instance", "graph_issues", "board_model", "board_runs", "board_actions",
              "events", "layers"),
    "acceptance": (),
    "scoped": ("adapter_rows", "board_compare", "board_grid", "board_layout", "board_live", "board_looks", "board_sections", "board_series", "board_view", "chart_format", "csv",
               "datasets_caption_edit", "datasets_layout", "datasets_packing", "datasets_paging", "datasets_scope", "datasets_selection", "dom", "fit_grid", "format", "graph_starters",
               "graph_layout", "graph_node_tabs", "graph_palette", "compare_model", "help_nav", "journal", "loss_chart", "memory_panel", "pages", "picture_swap", "search",
               "task_progress", "thumb_queue"),
}

LEVELS = {"guard": ("guard",), "acceptance": ("guard", "acceptance"), "all": ("guard", "acceptance", "scoped")}


def names(table: dict[str, tuple[str, ...]], level: str) -> list[str]:
    return [n for tier in LEVELS[level] for n in table[tier]]


def problems(table: dict[str, tuple[str, ...]], found: set[str]) -> list[str]:
    """What is wrong with the listing against the files that exist: a file not listed, a name listed twice or without a file."""
    listed = [n for tier in table.values() for n in tier]
    out = [f"not in a tier: {n}" for n in sorted(found - set(listed))]
    out += [f"listed twice: {n}" for n in sorted({n for n in listed if listed.count(n) > 1})]
    out += [f"no such file: {n}" for n in sorted(set(listed) - found)]
    return out
