# Contract: shape resolution

Python:
`graph/resolve.py`, hook `Node.resolve(params, env) -> Resolution` (`env` is the `Environment`: named machine services such as the model library; may be absent).

A node whose ports depend on typed text (a file path) sets `DynamicShape(check=True)`: the editor then resolves it when the document opens and when the person presses its Check button, not while typing, and marks the button when the params have moved on since.

A node whose ports depend on its params declares `DYNAMIC = DynamicShape(depends_on,
debounce_ms)` and overrides `resolve`. Ports may also follow what is wired in: `DynamicShape(wired=("encoders",))` makes the editor and the validator call `resolve(params, env, wired)` with `wired = {"encoders": [source output-port names, in wire order]}`, and re-resolve when a wire on that input is added or removed (the Conditioner grows a prompts input per wired text encoder this way). The request body then carries `"wired"`. All other nodes use the default, which returns
the static ports. `resolve` runs in the **server process**, while a person edits; it is
pure, fast (about 100 ms once the node modules are loaded), reads at most one bounded file header
through the shared cache, and never raises for bad input: it returns an `error` state.

`POST /api/v1/graphs/nodes/{class_name}/resolve` (404 `node_class_not_found` for an unknown class), body `{ "params": {...}, "settings": {...}, "wired": {...} }`:

```jsonc
{
  "state": "ready" | "needs_choice" | "error",
  "inputs":  [ PortInfo ],      // full resolved input list (static + dynamic + the sockets of incorporated parts)
  "outputs": [ PortInfo ],
  "choices": { "family": ["sdxl", "anima"] },   // computed dropdowns by port name
  "info": "SDXL checkpoint: denoiser + clip_l + clip_g + vae, bf16, 6.9 GB",
  "message": null,              // human reason for error / needs_choice
  "focus": null,                // port name the editor should highlight
  "detail": {}                  // free JSON for the node's own UI (e.g. adapter groups)
}
```

Client-only state: `resolving` (request in flight). It is never sent by the server.

States:

* `ready`: the shape is final for these params.
* `needs_choice`: ambiguous; `choices` and `focus` say what to decide; outputs may be
  empty. The validator reports it as an **error** (`needs_choice`).
* `error`: could not be resolved; `message` says why; the editor keeps the last good
  shape. The validator reports `resolve_error`.

Rules:

1. Responses are idempotent for equal `(class, params, settings)`.
2. The client tags requests with a sequence number and ignores superseded answers.
3. The graph validator calls the same `resolve` for every node, so what the editor
   showed is what a run is checked against.
4. A wire whose port vanished after a resolve is **dangling**: it stays in the document
   and the validator reports `unknown_output_port` / `unknown_input_port` .
