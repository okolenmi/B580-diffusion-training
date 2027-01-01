/* ---------------------------------------------------------------------------
   graph/dataset_flow.js -- caption channels follow the wires. A dataset named on one node decides what the channel pickers on the
   nodes it flows into can offer, so a change of dataset or of wiring is passed forward and every node that reads channels is redrawn.
   --------------------------------------------------------------------------- */

import { isChannelPicker } from "../lib/picker_options.js";
import { endpointHost } from "./doc.js";

export class DatasetFlow {
  constructor({ doc, shapes }) {
    this.doc = doc;
    this.shapes = shapes;
  }

  /** `reread(uid)` is called for every node whose channel list may have changed. */
  watch(reread) {
    const { doc, shapes } = this;
    const changed = (uid) => { for (const id of this._downstream(uid)) if (this._reads(id)) reread(id); };
    doc.on("node:params", (e) => {
      if (this._ports(e.uid).some((p) => p.name === e.name && (p.picker === "dataset" || p.picker === "new_channel"))) changed(e.uid);
    });
    for (const type of ["edge:add", "edge:remove"]) doc.on(type, (e) => changed(endpointHost(e.edge.to_node)));
    shapes.onShape((e) => changed(e.uid));
  }

  /** What reaches node `uid`: the datasets named on it or upstream, and the channels upstream nodes write. */
  feeding(uid) {
    const datasets = new Set();
    const written = new Set();
    for (const id of this._reach(uid, "to_node", "from_node")) {
      const params = this.doc.nodes.get(id)?.params || {};
      for (const port of this._ports(id)) {
        const value = params[port.name] ?? port.default;
        if (!value) continue;
        if (port.picker === "dataset") datasets.add(value);
        else if (port.picker === "new_channel" && id !== uid) written.add(value);
      }
    }
    return { datasets: [...datasets], written: [...written] };
  }

  _downstream(uid) {
    return this._reach(uid, "from_node", "to_node");
  }

  /** `uid` and every node a chain of wires leads to, following each wire from its `near` end to its `far` one. */
  _reach(uid, near, far) {
    const seen = new Set([uid]);
    for (const at of seen) {
      for (const edge of this.doc.edges) if (endpointHost(edge[near]) === at) seen.add(endpointHost(edge[far]));
    }
    return seen;
  }

  _ports(uid) {
    const node = this.doc.nodes.get(uid);
    return (node && this.shapes.shapeOf(node)?.inputs) || [];
  }

  _reads(uid) {
    return this._ports(uid).some(isChannelPicker);
  }
}
