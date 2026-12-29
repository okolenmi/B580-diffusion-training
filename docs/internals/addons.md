# Node addons

Optional parts attached to a node (or to the graph) instead of separate nodes: a warm-up, a region ladder, an anchor loss, a trigger.
Code: `graph/addons.py` (classes), `graph/addon_edit.py` (change a graph's addons without the editor), host nodes declare `ADDON_SLOTS`;
addon classes live beside their hosts (`nodes/train/addons.py`, `nodes/dataset/addons.py`, `nodes/train/triggers.py`). Saved format:
`contracts/graph-json.md` (rule 10); catalog fields: `contracts/catalog.md`.

## Model

- A host declares `AddonSlot(name, interface, many)`. An addon is defined by the interface of the slot it fills, so any host that declares
  the slot offers it. The host never imports an addon: it asks `self.addons` and gets objects that satisfy the interface.
- A slot with `many=True` holds an ordered list; the order is saved. Every host also has the `events` slot for addons that only react to events.
- A slot has a socket (`slot:<name>`): a wire from another node fills the slot like an addon would. A slot filled twice (addon and wire)
  is refused unless it is a `many` slot. The editor draws the socket only for an incorporated part (below), which only a node can fill;
  the other slots are filled from the Addons tab.
- An addon is saved as `{id, kind, enabled, params}`; `id` is stable inside its host. A disabled addon is neither built nor checked; its
  parameters stay in the file. An addon parameter can be wired like a node port.
- The validator reports problems with `addon_*` codes (unknown kind, not offered by this host, duplicate or bad id, slot taken, requires or
  conflicts, wired). `graph.addon_edit` (enable, configure, disable, remove, load an addon-set file) raises `AddonError` with the same messages.

## Incorporated parts: a node that becomes a piece of its host

A slot can also be filled by a node whose output type says `INCORPORATED = True` (`graph/ports.is_incorporated`). The wire then means more
than a value handed over: the host drives the object while it works (`BatchOrder` under the trainer's `order` socket).

- One output feeds one host. The validator refuses a second wire (`incorporation_shared`), and the editor moves the wire instead. Two hosts
  sharing a part with a state or a limit would undo each other's work.
- The host reads the part's settings at the time it uses them, so a change from outside applies without the host being rebuilt.
- The node that makes a part does no work itself; what the part does happens at the host's stage.
- The socket is always on the host's card, named as the part's node is (not behind the Optional tab).
- The editor draws the wire thick and the sockets as diamonds.

Use it for what is a piece of a mechanism: an iterator, a budget, a cache. A value a node only reads is an ordinary input.

The trainer's parts are `Batch Order`, `Trainer Budget` and `Cache Manager`. The manager is a host too: the caches are
wired into its ordinary `caches` input, and being incorporated, one cache cannot be given to two managers. A new kind of
cache subclasses `engine.caches.CachePart`: `open(run, max_bytes)` sets it up and returns what is called with each batch.

## Events travel up a chain of scopes

An event is offered to the handlers at its source, then to each enclosing scope up to the graph (`graph.events.GRAPH`), and a handler
may call `stop()` to keep it from rising further (handlers of its own scope still run). A trigger such as Every N Steps is placed where
its scope is meant: on the trainer, or on the graph. A consumer such as Save Adapter declares its `EventIn` as `scoped`: it then hears
events whose emitter's scope chain contains its own scope, with no wire. An explicit event wire still joins two nodes directly
(`contracts/events.md` for the event types and dispatch rules).

## Adding an addon

1. Pick the slot interface from a host that declares it (or add a slot to a host: one `AddonSlot` and a call to `self.addons`).
2. Write the `Addon` subclass: `DISPLAY_NAME`, `SLOT`, its ports and groups, and `make(inp)` returning the collaborator (`self.host` is the host context). Declaration, `inp`, `emit`, `error` and the checks are the node's own (`graph/element.py`); a base other addons build on says `base=True`.
3. To have it on by default, list its class name in the host's `DEFAULT_ADDONS`: the editor adds it with the node (starters add theirs explicitly).
4. It is discovered with the nodes (`NodeRegistry`); the editor lists it in the host's Addons tab. Cover it in `tests/check_addons.py`.

## Live frames: a node showing what a node upstream is making

`Node.LIVE_FRAMES` lists the kinds of live frame a node can show (Preview Image: `"image"`). While a node runs, its context answers
`live_consumers(kind)` with the nodes downstream that list the kind, and `send_live(kind, frame)` reports the frame on each one's `node:<uid>`
stream. So the Live preview addon of the Sampler (`nodes/generate/live_preview.py`) decodes nothing when no Preview Image is downstream, needs
no wire to it, and the finished image arrives on the same stream afterwards. A frame with `live: true` is a look at a picture still forming:
`step`, `total`, and one file replaced at every look, told apart by `v`.
