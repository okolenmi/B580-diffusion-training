# Contract: catalog

Python: `graph/catalog.py`.
`GET /api/v1/catalog` (`?refresh=true` scans the node packages again) returns:

```jsonc
{
  "catalog_format": 1,
  "nodes": [ NodeInfo ],
  "addon_kinds": [ {kind, name, doc, slot, fits, requires, conflicts, inputs: [PortInfo], groups, events_in, events_out} ],
  "settings": [ SettingSpec ],            // core + contributed (see settings.md)
  "handle_types": { "ClipLPart": ["ClipLPart", "ModelPart", "object"] },
  "families": [ { "id": "sdxl", "label": "SDXL" } ],
  "load_errors": [ { "module": "...", "error": "..." } ]
}
```

`NodeInfo`:

```jsonc
{
  "class_name": "LoadModelNode",
  "display_name": "Load Model",
  "category": "Model",                    // palette location, "A / B" for nested
  "doc": "...",
  "inputs":  [ PortInfo ],
  "outputs": [ PortInfo ],
  "addon_slots": [ {name, socket, many, doc} ],   // where addons fit; every host has "events". "inputs" lists the socket of each incorporated part's slot
  "possible_inputs": [ PortInfo ],    // dynamic nodes only: connectors the node may have once its params are set;
  "possible_outputs": [ PortInfo ],   //   the editor lists them in their own section when it suggests nodes for a wire
  "groups":  [ { "id": "main", "label": "Source", "collapsed": false,
                 "advanced": false, "visible_when": null, "doc": "" } ],
  "events_in":  [ EventPortInfo ],
  "events_out": [ EventPortInfo ],
  "modules": [ DisplayModuleInfo ],
  "default_addons": [ "LivePreviewAddon" ],   // addon kinds the editor adds with the node when it is taken from the palette (starters list theirs)
  "live_frames": [ "image" ],                // kinds of live frame the node can show: a node upstream sends them only when a node downstream lists the kind
  "actions": [ {name, label, event, doc, confirm, needs, needs_label} ],   // what a page may ask of the node while it runs (contracts/apps.md)
  "reads_settings": [ "device.default" ],
  "settings": [ SettingSpec ],            // contributed by this class
  "dynamic": null | { "depends_on": ["scope", "file"], "debounce_ms": 300, "wired": [], "check": false },
  "has_diagnostics": false,
  "research": false,                         // an experiment: offered and accepted only in a graph whose Research mode (setting graph.research) is on
  "accepts_unfinished": false
}
```

`PortInfo`:

```jsonc
{
  "name": "file", "label": "File", "type": "str",
  "type_mro": ["str", "object"],          // names, most specific first; wire check
  "required": true, "default": null, "doc": "",
  "group": "main", "advanced": false, "unit": "",
  "minimum": null, "maximum": null, "step": null,
  "choices": null,                        // closed list for str ports
  "picker": null,                         // scope name: list files from that folder
  "visible_when": null,                   // [other_port, value | [values]]
  "widget_only": false,                   // no wire socket
  "multi": false,                         // several wires allowed; arrives as a list
  "when": "live",                         // outputs: "live" = made by build, "final" = made by the node's run (wired nodes wait for it)
  "incorporated": false,                  // the node wired from here becomes a part of the one host it feeds (drawn as a thick wire)
  "resource": false,                      // the type is a live object with one owner (the training session), not a value; the editor draws the socket square
  "field": true,                          // primitive type: shown as a widget
  "ui": { "widget": "path", "rows": 3, "placeholder": "" }   // advisory hints only
}
```

`EventPortInfo`: `{name, label, doc, payload, payload_mro, scoped}` (`scoped` only on inputs).

`DisplayModuleInfo`: the existing module shape (`name, kind, title, series[],
pattern, exclude, cadence, x, scale, value_key, total_key, reference_key, doc,
size, group, on_by_default`). `group` is one of `overview, loss, speed, memory, pictures, files` (what the display is about: the tabs of a
node's monitor and the sections a new monitor view is laid out in); `on_by_default` false keeps it out of a new monitor (it is still offered).

Rules:

1. `catalog_format` increments only on an incompatible change to this document.
2. `type_mro` lets the browser decide wire compatibility exactly as the server does:
   an output satisfies an input when the input's type name is in the output's
   `type_mro`, or when either side's type is `Any` (the server's `types_compatible`
   accepts `Any` on either side; that is how Load's item, whose kind is known only
   once a file is read, can feed a typed input).
3. Order of `inputs` and `groups` is display order.
4. The catalog never instantiates a node. It does import the node modules, and those import `engine` and torch: it needs the ML stack, so it is
   built on the first catalog request after the install, not when the server starts (the server itself starts without it,
   `backend/tests/test_server_imports.py`).
5. A port with `picker: "model_file"` lists the files of the folder named by its `ui.picker_scope`, else by the node's `scope` value (`checkpoints`, `loras`, ...) from
   `GET /api/v1/catalog/models/{scope}` -> `{scope, files: [relative names]}`; `picker: "dataset"` lists the dataset names
   of `GET /api/v1/catalog/libraries`. The caption pickers list the channels (`datasets.md`) of the datasets that reach the node through its wires, plus those that
   nodes upstream write: `channel` picks one, `new_channel` may also name a new one, `channels` takes several, space separated (`graph/dataset_flow.js`).

## Starters

`GET /api/v1/starters` -> `{ "starters": [{ name, label, doc, options: [{ name, label, type, default, doc, required, advanced, choices?, picker?, scope? }] }] }`.
`POST /api/v1/starters/{name}` with `{ "options": {...} }` -> the format-3 document, to be loaded as it is (nodes carry no layout: the editor arranges them).
404 `starter_not_found`; 422 `invalid_query` for a missing required option, an option the form does not have, or a value the starter refuses.
The form holds only the choices made before a graph exists; every other option is a parameter of a node.
