"""Self-checks for graph: declarations, document, validation, runtime, events, settings, resolve.

    python -m tests.check_graph_core
"""

from __future__ import annotations

import json
import threading
import time

from graph import (Inputs, diagnose_node, Edge, EpochEnding, EventHub, EventIn, EventOut, GraphDoc, GraphFormatError, GraphRunner,
                     Node, NodeRegistry, NodeSpec, Port, build_catalog, parse, resolve_node)
from graph.document import FORMAT, new_uid
from graph.events import (EventDeliveryError, EventHandlerError, EventLoopError, EventThreadError, Wire)
from graph.catalog import node_info
from graph.settings import SettingsError, SettingsRegistry
from graph.schedule import RUN, BUILD, Schedule
from . import toy_nodes
from .support import check, raises, run

REGISTRY = NodeRegistry(packages=("tests.toy_nodes",))


def uid(n: int) -> str:
    return "n_" + "abcdefghijklmnop"[n] * 6


def doc(nodes, edges=(), event_edges=(), settings=None) -> GraphDoc:
    specs = tuple(NodeSpec(uid(i), cls, dict(params)) for i, (cls, params) in enumerate(nodes))
    to_edge = lambda e: Edge(uid(e[0]), e[1], uid(e[2]), e[3])  # noqa: E731
    return GraphDoc(specs, tuple(map(to_edge, edges)), tuple(map(to_edge, event_edges)), settings or {})


class Frames:
    def __init__(self):
        self.frames: list[tuple[str, dict]] = []

    def report(self, stream, frame):
        self.frames.append((stream, frame))


def codes(validation) -> set[str]:
    return {i.code for i in validation.issues}


def runner(**kw) -> GraphRunner:
    return GraphRunner(REGISTRY, **kw)


def declarations():
    # abstract-free classes are linted at definition, so build bad ones with type()
    def define(**attrs):
        return type("Bad", (Node,), {"make": lambda self, i: {}, **attrs})
    raises(TypeError, lambda: define(
        INPUTS={f"f{i}": Port(f"f{i}", int, required=False) for i in range(9)}, OUTPUTS={"x": Port("x", int)}),
        "more than eight fields without groups is refused", "GROUPS")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)},
                                     INPUTS={"a": Port("a", int, group="nope")}), "unknown group", "unknown group")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)},
                                     INPUTS={"a": Port("a", int, visible_when=("zzz", 1))}), "visible_when typo")
    raises(TypeError, lambda: define(), "no outputs and not dynamic", "no OUTPUTS")
    raises(TypeError, lambda: define(OUTPUTS={"y": Port("x", int)}), "port name must match its key")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)},
                                     EVENTS_IN={"e": EventIn(EpochEnding, handler="missing")}), "missing handler")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)},
                                     EVENTS_OUT={"e": EventOut(int)}), "payload must be an EventType")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)}, DYNAMIC=toy_nodes.DynamicNode.DYNAMIC),
           "DYNAMIC needs depends_on ports and resolve()")
    raises(TypeError, lambda: define(OUTPUTS={"x": Port("x", int)}, POSSIBLE_OUTPUTS={"z": Port("z", int)}),
           "possible ports on a static node", "DYNAMIC")
    raises(TypeError, lambda: define(INPUTS={"file": Port("file", str, required=False)}, DYNAMIC=toy_nodes.DynamicNode.DYNAMIC,
                                     POSSIBLE_INPUTS={"file": Port("file", str)}), "a possible port repeats a certain one")
    check(toy_nodes.DynamicNode.POSSIBLE_OUTPUTS and node_info(toy_nodes.DynamicNode)["possible_outputs"][0]["name"] == "value",
          "a dynamic node's possible outputs reach the catalog")
    raises(ValueError, lambda: Port("p", str, choices=("a",), default="b"), "default outside choices")
    raises(ValueError, lambda: Port("p", int, minimum=5, maximum=1), "min above max")
    check(toy_nodes.GroupedNode.GROUPS[1].collapsed, "a node with groups and ten fields is accepted")


def document():
    raw = {"format": FORMAT, "settings": {"device.default": "cpu"}, "extra_key": 7,
           "nodes": [{"uid": uid(0), "class_name": "ConstNode", "params": {"value": 2}, "title": "two",
                      "layout": {"x": 1}}],
           "edges": [], "event_edges": [], "views": [{"name": "v"}]}
    parsed = parse(raw)
    out = parsed.as_dict()
    check(out["extra_key"] == 7 and out["nodes"][0]["title"] == "two", "round trip keeps extras and titles")
    check(parse(out).as_dict() == out, "parse(as_dict()) is stable")
    check(parsed.for_run().nodes[0].layout == {} and parsed.for_run().views == (), "for_run strips layout and views")
    raises(GraphFormatError, lambda: parse({"format": 2, "nodes": []}), "other formats are refused", "format")
    raises(GraphFormatError, lambda: parse({"format": FORMAT, "nodes": [{"uid": 1, "class_name": "x"}]}), "bad uid type")
    raises(GraphFormatError, lambda: parse({"format": FORMAT, "edges": [{"from_node": "a"}]}), "partial edge")
    u = new_uid(); check(len(u) == 8 and u.startswith("n_"), f"new_uid shape {u}")
    check(new_uid({u}) != u, "new_uid avoids existing")
    raises(ValueError, lambda: Schedule(["a", "b"], [Edge("a", "p", "b", "q"), Edge("b", "p", "a", "q")], lambda u: False, lambda e: False).steps(),
           "cycle raises", "cycle")


def schedule():
    """Observers of a long node are built before it runs; a node that needs its result waits for the run; a result that the long node's
    own observer needs is a cycle."""
    long_edge, result_edge = Edge("long", "live", "watch", "x"), Edge("long", "done", "after", "x")
    plan = Schedule(["after", "long", "watch"], [long_edge, result_edge], lambda u: u == "long", lambda e: e is result_edge).steps()
    check([(s.kind, s.uid) for s in plan] == [(BUILD, "long"), (BUILD, "watch"), (RUN, "long"), (BUILD, "after")],
          f"the observer is built before the run, the node that needs the result after it ({[(s.kind[0], s.uid) for s in plan]})")
    plan = Schedule(["a", "b", "c"], [Edge("a", "o", "b", "i"), Edge("b", "o", "c", "i")], lambda u: False, lambda e: False).steps()
    check([s.uid for s in plan] == ["a", "b", "c"] and all(s.kind == BUILD for s in plan), "a graph without long nodes builds in data order")
    plan = Schedule(["emit", "listen"], [], lambda u: False, lambda e: False, lambda u: {"listen"} if u == "emit" else set()).steps()
    check([s.uid for s in plan] == ["listen", "emit"], "a subscriber of events is built before its emitter when nothing prevents it")
    plan = Schedule(["a", "b"], [], lambda u: False, lambda e: False, early=frozenset({"b"})).steps()
    check([s.uid for s in plan] == ["b", "a"], "a node that listens without a wire is built ahead of the others that are ready")
    raises(ValueError, lambda: Schedule(["long", "x"], [Edge("long", "done", "x", "i"), Edge("x", "o", "long", "i")], lambda u: u == "long",
                                        lambda e: e.from_node == "long").steps(), "a node that the long node needs cannot wait for its result", "cycle")
    size = 4000
    started = time.time()
    plan = Schedule([f"n{i:05d}" for i in range(size)], [], lambda u: False, lambda e: False).steps()
    flat = time.time() - started
    chain = [Edge(f"n{i:05d}", "o", f"n{i + 1:05d}", "i") for i in range(size - 1)]
    started = time.time()
    plan2 = Schedule([f"n{i:05d}" for i in reversed(range(size))], chain, lambda u: False, lambda e: False).steps()
    linked = time.time() - started
    check(len(plan) == size and [s.uid for s in plan2] == [f"n{i:05d}" for i in range(size)] and max(flat, linked) < 5,
          f"ordering {size} nodes, independent and chained, stays fast ({flat:.2f} s, {linked:.2f} s)")


def validation():
    good = doc([("ConstNode", {"value": 1.0}), ("ConstNode", {}), ("AddNode", {})],
               edges=[(0, "value", 2, "terms"), (1, "value", 2, "terms")])
    v = runner().validate(good)
    check(v.ok and v.order == [uid(0), uid(1), uid(2)], f"valid graph passes ({[i.code for i in v.issues]})")

    bad_class = runner().validate(doc([("Nope", {})]))
    check("unknown_class" in codes(bad_class), "unknown class")
    check("missing_required_input" in codes(runner().validate(doc([("AddNode", {}), ("SaverNode", {})]))),
          "required wire missing")
    check("invalid_choice" in codes(runner().validate(doc([("ChoiceNode", {"mode": "z"})]))), "invalid choice")
    check("type_mismatch" in codes(runner().validate(doc([("ConstNode", {"value": "x"})]))), "type mismatch")
    check("research_node" in codes(runner().validate(doc([("ExperimentNode", {})]))) and "research_node" not in codes(runner().validate(
        doc([("ExperimentNode", {})], settings={"graph.research": True}))) and "research_node" not in codes(runner().validate(doc([("ConstNode", {})]))),
          "a research node is refused unless the graph's Research mode is on; other nodes are not affected")
    check("unknown_param" in codes(runner().validate(doc([("ConstNode", {"bogus": 1})]))), "unknown param")
    check("out_of_range" in codes(runner().validate(doc([("ChoiceNode", {"n": 11})]))), "above maximum")
    check("incompatible_types" in codes(runner().validate(
        doc([("ConstNode", {}), ("SaverNode", {})], edges=[(0, "value", 1, "model")]))), "incompatible wire")
    check("unknown_output_port" in codes(runner().validate(
        doc([("ConstNode", {}), ("AddNode", {})], edges=[(0, "nope", 1, "terms")]))), "unknown output port")
    check("unknown_input_port" in codes(runner().validate(
        doc([("ConstNode", {}), ("AddNode", {})], edges=[(0, "value", 1, "nope")]))), "unknown input port")
    check("multiple_wires_to_input" in codes(runner().validate(
        doc([("ConstNode", {}), ("ConstNode", {}), ("ConstNode", {})],
            edges=[(0, "value", 2, "value"), (1, "value", 2, "value")]))), "two wires into a single port")
    check("edge_unknown_node" in codes(runner().validate(
        GraphDoc((NodeSpec(uid(0), "ConstNode"),), (Edge(uid(0), "value", "n_zzzzzz", "x"),)))), "edge to a missing node")
    check("cycle" in codes(runner().validate(
        doc([("PassNode", {}), ("PassNode", {})], edges=[(0, "model", 1, "model"), (1, "model", 0, "model")]))), "cycle")
    check("invalid_uid" in codes(runner().validate(GraphDoc((NodeSpec("bad", "ConstNode"),)))), "uid pattern")
    check("duplicate_uid" in codes(runner().validate(
        GraphDoc((NodeSpec(uid(0), "ConstNode"), NodeSpec(uid(0), "ConstNode"))))), "duplicate uid")
    check("invalid_setting" in codes(runner().validate(doc([("ConstNode", {})], settings={"memory.vram_max_mb": 1}))),
          "setting below minimum")
    sw = [i for i in runner().validate(doc([("ConstNode", {})], settings={"mystery.key": 1})).issues]
    check(sw and sw[0].severity == "warning" and sw[0].code == "unknown_setting", "unknown setting is a warning")
    check("invalid_setting" in codes(runner().validate(doc([("ConstNode", {})], settings={
        "memory.vram_min_mb": 4096, "memory.vram_max_mb": 2048}))), "floor above budget")
    # events
    check("event_incompatible" in codes(runner().validate(doc(
        [("EpochLoopNode", {}), ("ListenerNode", {}), ("TableNode", {})],
        edges=[], event_edges=[(0, "epoch_ending", 1, "prompts_changed")]))), "event payload mismatch")
    check("unknown_event_in" in codes(runner().validate(doc(
        [("EpochLoopNode", {}), ("ListenerNode", {})], event_edges=[(0, "epoch_ending", 1, "nope")]))), "unknown event in")
    check("unknown_event_out" in codes(runner().validate(doc(
        [("EpochLoopNode", {}), ("ListenerNode", {})], event_edges=[(0, "nope", 1, "prompts_changed")]))), "unknown event out")
    # dynamic shape
    dyn = lambda f: doc([("DynamicNode", {"file": f}), ("SaverNode", {})], edges=[(0, "denoiser", 1, "model")])  # noqa: E731
    check("unknown_output_port" in codes(runner().validate(dyn("small"))), "wire to a vanished port is reported")
    wired = runner().validate(doc([("DynamicNode", {"file": "full"}), ("WiredNode", {})], edges=[(0, "denoiser", 1, "feeds")]))
    check(any("for_denoiser" in r.inputs for r in wired.resolutions.values()), "a node's ports can follow what is wired into it (resolve gets the source port names)")
    check("needs_choice" in codes(runner().validate(doc([("DynamicNode", {"file": "ambiguous"})]))), "needs_choice is an error")
    check("resolve_error" in codes(runner().validate(doc([("DynamicNode", {"file": "broken"})]))), "resolve error")
    check("shape_resolution_failed" in codes(runner().validate(doc([("DynamicNode", {"file": "raises"})]))),
          "a raising resolver becomes an issue")
    ok = runner().validate(doc([("DynamicNode", {"file": "full"}), ("ConstNode", {})]))
    check(ok.ok and set(ok.resolutions[uid(0)].outputs) == {"vae", "denoiser"}, "dynamic outputs resolve")


def running():
    r = runner()
    out = r.run(doc([("ConstNode", {"value": 2.0}), ("ConstNode", {"value": 3.5}), ("AddNode", {})],
                    edges=[(0, "value", 2, "terms"), (1, "value", 2, "terms")]))
    sums = [x for x in out.results if x.uid == uid(2)][0].outputs
    check(out.ok and sums["sum"] == 5.5 and sums["order"] == [2.0, 3.5], "multi port arrives in wire order")
    flipped = r.run(doc([("ConstNode", {"value": 2.0}), ("ConstNode", {"value": 3.5}), ("AddNode", {})],
                        edges=[(1, "value", 2, "terms"), (0, "value", 2, "terms")]))
    check([x for x in flipped.results if x.uid == uid(2)][0].outputs["order"] == [3.5, 2.0], "wire order, not uid order")
    check(r.run(doc([("AddNode", {})])).ok, "an empty multi port arrives as an empty list")
    check(r.run(doc([("ChoiceNode", {})])).results[0].outputs["out"] == "a", "defaults are filled for absent ports")
    bad = r.run(doc([("ConstNode", {"value": "x"})]))
    check(not bad.ok and bad.error.startswith("graph invalid"), "an invalid graph does not run")
    fail = r.run(doc([("FailingNode", {}), ("ConstNode", {})]))
    check(not fail.ok and "boom" in fail.error and fail.results[0].state == "failed", "a failing node ends the run")
    check(len(fail.results) == 1, "nothing runs after a failure")
    frames = Frames()
    runner(reporter=frames).run(doc([("ConstNode", {})]))
    states = [f["state"] for s, f in frames.frames if f.get("kind") == "node_state"]
    runs = [f["state"] for s, f in frames.frames if f.get("kind") == "run"]
    check(states == ["running", "done"] and runs == ["run_started", "run_finished"], f"state frames {states} {runs}")
    stamps = [f["t"] for s, f in frames.frames if "t" in f]
    check(stamps and all(abs(t - time.time()) < 60 for t in stamps), "run frames carry the wall clock, the base of the memory readings on the same stream")
    # stop handling
    plain = doc([("TrainerLikeNode", {"steps": 5, "cancel_at": 2})])
    requested = r.run(plain)
    check(requested.ok and requested.stopped, "an emitted StopRequested stops the run cleanly, without wiring")
    event_stop = doc([("TrainerLikeNode", {"steps": 5, "cancel_at": 2}), ("PassNode", {}), ("SaverNode", {}),
                      ("ConstNode", {})],
                     edges=[(0, "model", 1, "model"), (0, "model", 2, "model")])
    ev = threading.Event()
    class Stopper:
        def report(self, stream, frame):
            if frame.get("kind") == "event" and frame.get("summary", {}).get("step") == 2:
                ev.set()
    stopped = runner(reporter=Stopper()).run(event_stop, cancel_event=ev)
    by = {x.uid: x for x in stopped.results}
    check(stopped.stopped and stopped.ok, "a stop is not a failure")
    check(by[uid(1)].state == "skipped" and by[uid(3)].state == "skipped", "ordinary nodes are skipped after a stop")
    check(by[uid(2)].state == "done" and by[uid(2)].outputs["saved"] == "partial",
          "a node that accepts unfinished input still runs, and sees it is partial")


def events():
    toy_nodes.SwapNode.log.clear()
    toy_nodes.ListenerNode.log.clear()
    nodes = [("TableNode", {}), ("SwapNode", {}), ("ListenerNode", {}), ("EpochLoopNode", {"epochs": 3})]
    edges = [(0, "table", 1, "table"), (1, "table", 3, "table")]
    wires = [(3, "epoch_ending", 1, "epoch_ending"), (1, "prompts_changed", 2, "prompts_changed")]
    d = doc(nodes, edges, wires)
    v = runner().validate(d)
    check(v.ok and v.order.index(uid(2)) < v.order.index(uid(1)), f"subscriber is built before its emitter: {v.order}")
    frames = Frames()
    out = runner(reporter=frames).run(d)
    observed = [x for x in out.results if x.uid == uid(3)][0].outputs["observed"]
    check(out.ok, f"event graph runs ({out.error})")
    check(observed == [["tag-1"], ["tag-2"], ["tag-3"]],
          f"the handler finished before the emitter continued (barrier): {observed}")
    check(toy_nodes.SwapNode.log == [("swap", 0), ("swap", 1), ("swap", 2)], "handlers ran once per event, in order")
    check(toy_nodes.ListenerNode.log == [1, 2, 3],
          f"a handler's own emit reached the next subscriber: {toy_nodes.ListenerNode.log}")
    kinds = [f for s, f in frames.frames if f.get("kind") == "event"]
    check(len(kinds) == 6 and kinds[0]["type"] == "EpochEnding" and kinds[0]["summary"] == {"epoch": 0, "samples": 10},
          f"events are mirrored with summaries ({len(kinds)} frames)")
    check(all(f["seq"] == i + 1 for i, f in enumerate(kinds)), "mirrored frames are numbered")

    # direct hub rules
    class Boom(Node):
        INPUTS = {}; OUTPUTS = {"x": Port("x", int)}
        EVENTS_IN = {"e": EventIn(EpochEnding, handler="h")}
        def make(self, i): return {"x": 1}  # noqa: E704
        def h(self, ev, ctx): raise ValueError("handler broke")
    hub = EventHub()
    hub.connect(Wire("a", "e", "b", "e"), "h")
    hub.attach("b", Boom())
    raises(EventHandlerError, lambda: hub.emit("a", "e", EpochEnding(0, 1)), "a handler failure is attributed", "b.e")
    hub2 = EventHub()
    hub2.connect(Wire("a", "e", "b", "e"), "h")
    raises(EventDeliveryError, lambda: hub2.emit("a", "e", EpochEnding(0, 1)), "emit to an unbuilt subscriber", "before")

    class Echo(Node):
        INPUTS = {}; OUTPUTS = {"x": Port("x", int)}
        EVENTS_IN = {"e": EventIn(EpochEnding, handler="h")}
        EVENTS_OUT = {"o": EventOut(EpochEnding)}
        def make(self, i): return {"x": 1}  # noqa: E704
        def h(self, ev, ctx): ctx.emit("o", ev)
    hub3 = EventHub()
    hub3.connect(Wire("a", "e", "b", "e"), "h")
    hub3.connect(Wire("b", "o", "b", "e"), "h")
    hub3.attach("b", Echo())
    raises(EventLoopError, lambda: hub3.emit("a", "e", EpochEnding(0, 1)), "a re-entrant loop is stopped", "loop")

    hub4 = EventHub()
    box = []
    def worker():
        try:
            hub4.emit("a", "e", EpochEnding(0, 1))
        except EventThreadError as exc:
            box.append(exc)
        hub4.post("a", "e", EpochEnding(1, 1))
    t = threading.Thread(target=worker); t.start(); t.join()
    check(len(box) == 1, "emit from another thread is refused")
    got = []
    class Sink(Node):
        INPUTS = {}; OUTPUTS = {"x": Port("x", int)}
        EVENTS_IN = {"e": EventIn(EpochEnding, handler="h")}
        def make(self, i): return {"x": 1}  # noqa: E704
        def h(self, ev, ctx): got.append(ev.epoch)
    hub4.connect(Wire("a", "e", "s", "e"), "h"); hub4.attach("s", Sink())
    check(hub4.drain() == 1 and got == [1], "posted events are delivered by drain on the run thread")
    hub4.mark_stopped(); hub4.emit("a", "e", EpochEnding(2, 1))
    check(got == [1], "dispatch stops after a stop")


def settings_checks():
    r = runner()
    out = r.run(doc([("SettingsReaderNode", {})], settings={"device.default": "cpu"}))
    check(out.ok and out.results[0].outputs["device"] == "cpu", "graph setting reaches the node")
    out = runner(app_defaults={"device.default": "xpu:1"}).run(doc([("SettingsReaderNode", {})]))
    check(out.results[0].outputs["device"] == "xpu:1", "app default is used when the graph has none")
    out = runner(app_defaults={"device.default": "xpu:1"}).run(
        doc([("SettingsReaderNode", {})], settings={"device.default": "cpu"}))
    check(out.results[0].outputs["device"] == "cpu", "graph value beats app default")
    out = r.run(doc([("SettingsReaderNode", {"undeclared": True})]))
    check(not out.ok and "READS_SETTINGS" in out.error, "reading an undeclared key fails the node")
    snap = SettingsRegistry().snapshot({"seed.base": 5})
    check(snap.get("seed.base") == 5 and snap.origin("seed.base") == "graph" and snap.origin("device.default") == "default",
          "origin is tracked")
    raises(SettingsError, lambda: snap.get("no.such"), "unknown key raises")
    from graph.settings import SettingSpec
    dup = SettingsRegistry([SettingSpec("device.default", "x", "str", "a", contributed_by="n")])
    check(dup.errors and "duplicate" in dup.errors[0], "duplicate contributions are reported")


def dynamic_and_catalog():
    res = resolve_node(REGISTRY, "DynamicNode", {"file": "full"})
    check(res["state"] == "ready" and [p["name"] for p in res["outputs"]] == ["vae", "denoiser"], "resolve returns ports")
    check(resolve_node(REGISTRY, "DynamicNode", {"file": "ambiguous"})["choices"] == {"file": ["a", "b"]}, "computed choices")
    check(resolve_node(REGISTRY, "DynamicNode", {"file": "raises"})["state"] == "error", "a raising resolver is an error state")
    raises(KeyError, lambda: resolve_node(REGISTRY, "Nope", {}), "unknown class")
    check(diagnose_node(REGISTRY, "DynamicNode", {"file": "m.safetensors"}) == {"file": ["looked at 'm.safetensors'"]},
          "diagnostics are the node's advice by input name")
    raises(ValueError, lambda: diagnose_node(REGISTRY, "DynamicNode", {"file": "unreadable"}), "a node's own error reaches the caller")
    raises(KeyError, lambda: diagnose_node(REGISTRY, "Nope", {}), "diagnostics of an unknown class")
    cat = build_catalog(REGISTRY)
    text = json.dumps(cat)
    check(cat["catalog_format"] == 1 and not cat["load_errors"], f"catalog builds ({cat['load_errors']})")
    info = {n["class_name"]: n for n in cat["nodes"]}
    check(info["DynamicNode"]["has_diagnostics"] is True and info["AddNode"]["has_diagnostics"] is False, "diagnostics are flagged")
    check(info["DynamicNode"]["dynamic"] == {"depends_on": ["file"], "debounce_ms": 300, "wired": [], "check": False}, "dynamic marker is served")
    check([g["id"] for g in info["GroupedNode"]["groups"]] == ["main", "more"], "groups are served")
    check(info["AddNode"]["inputs"][0]["multi"] is True, "multi flag is served")
    check(info["EpochLoopNode"]["events_out"][0]["payload"] == "EpochEnding", "event ports are served")
    check("OtherHandle" in cat["handle_types"] and "object" in cat["handle_types"]["OtherHandle"], "handle MRO is served")
    check(info["SettingsReaderNode"]["reads_settings"] == ["device.default"], "READS_SETTINGS is served")
    check(len(text) > 1000 and info["ConstNode"]["display_name"] == "Const", "display names are derived")


def named_tasks():
    from graph import ExecutionContext

    class Frames:
        def __init__(self):
            self.frames = []

        def report(self, stream, frame):
            self.frames.append((stream, frame))

    reporter = Frames()
    context = ExecutionContext(reporter=reporter).scoped("n_task", (), "test")
    with context.task("Encoding", total=3) as task:
        task.update(1)
        task.update(3)
    states = [f["state"] for s, f in reporter.frames if s == "task"]
    check(states[0] == "started" and states[-1] == "finished" and all(f["node"] == "n_task" and f["title"] == "Encoding" for _, f in reporter.frames),
          "a task reports that it started and finished, under its title and its node")
    check(reporter.frames[-1][1]["done"] == 3 and reporter.frames[-1][1]["ok"] is True and len(states) <= 4, "progress is throttled but the last count always arrives")
    try:
        with context.task("Failing"):
            raise ValueError("x")
    except ValueError:
        pass
    check(reporter.frames[-1][1]["ok"] is False, "a task that raised says so, and the error still propagates")
    ExecutionContext().task("quiet").__enter__()  # a context without a reporter ignores tasks


def displays():
    """The sentence and result kinds name what they read; without it the declaration is refused."""
    from graph import DisplayModule, Series

    raises(ValueError, lambda: DisplayModule("s", "line", "S"), "a line needs the key that holds its sentence", "value_key")
    raises(ValueError, lambda: DisplayModule("r", "result", "R"), "a result needs the keys it lists", "Series")
    line = DisplayModule("s", "line", "S", value_key="status")
    result = DisplayModule("r", "result", "R", series=(Series("step", "step"),))
    check(line.as_dict()["value_key"] == "status" and result.as_dict()["series"][0]["key"] == "step", "both reach the catalog as dicts")
    raises(ValueError, lambda: DisplayModule("s", "line", "S", value_key="status", group="nowhere"), "a group outside the vocabulary is refused", "group")
    kept = line.as_dict()
    check(kept["group"] == "overview" and kept["on_by_default"] is True, "a display is part of the overview and on by default unless it says otherwise")
    from nodes.train.trainer import DiffusionTrainerNode
    by_name = {m.name: m for m in DiffusionTrainerNode.MODULES}
    check(by_name["loss"].group == "loss" and by_name["memory"].group == "memory" and by_name["timing"].on_by_default is False,
          "the trainer's displays are grouped, and the one that needs a setting is not on by default")


def actions():
    """A page's command reaches a running node between its steps and is answered; declarations are checked; nothing a page sends
    can choose the event."""
    from graph import ActionDispatcher, ActionModule, CheckpointDue, SaveRequested

    def declare_bad() -> None:
        class Bad(Node):
            OUTPUTS = {"x": Port("x", int)}
            EVENTS_IN = {"go": EventIn(SaveRequested, handler="on_go")}
            ACTIONS = (ActionModule("a", "A", "missing"),)

            def make(self, inputs):
                return {"x": 1}

            def on_go(self, event, ctx):
                pass

    raises(TypeError, declare_bad, "an action naming an event outside EVENTS_IN is refused when the class is declared", "EVENTS_IN")
    raises(ValueError, lambda: ActionModule("a", "A", "go", needs=CheckpointDue), "needs asks for a label", "needs_label")

    info = node_info(toy_nodes.ActionTrainerNode)
    check(info["actions"][0]["needs"] == "CheckpointDue" and info["events_in"][0]["scoped"] is False, "the catalog lists the action and whether an event is scoped")

    frames = Frames()
    dispatcher = ActionDispatcher(frames)
    sent: list = []

    def hook(step: int) -> None:
        if step == 2:
            command = {"id": "c1", "node": uid(1), "action": "save_now", "reason": "from the page"}
            worker = threading.Thread(target=lambda: dispatcher.dispatch(command))
            worker.start()
            worker.join()
            sent.append(step)
        if step == 3:
            for bad in ({"id": "c2", "node": uid(1), "action": "nope"}, {"id": "c3", "node": "n_zzzzzz", "action": "save_now"}):
                dispatcher.dispatch(bad)

    toy_nodes.STEP_HOOK[:] = [hook]
    try:
        graph = doc([("CheckpointCollectorNode", {}), ("ActionTrainerNode", {"steps": 4})])
        outcome = GraphRunner(REGISTRY, reporter=frames, commands=dispatcher).run(graph)
    finally:
        toy_nodes.STEP_HOOK.clear()
    check(outcome.error is None, "a run with a live action completes")
    heard = toy_nodes.CheckpointCollectorNode.HEARD
    check(heard == [(2, "manual")], f"the saver heard one checkpoint, at step 2, with the node's own reason not the page's: {heard}")
    answers = [(f["id"], f["status"]) for s, f in frames.frames if f.get("kind") == "action"]
    check(answers[:2] == [("c1", "queued"), ("c1", "delivered")], f"a command is queued, then delivered: {answers}")
    check(("c2", "rejected") in answers and ("c3", "rejected") in answers, "an unknown action or node is rejected, not ignored")
    dispatcher.dispatch({"id": "c4", "node": uid(1), "action": "save_now"})
    check(frames.frames[-1][1]["status"] == "rejected", "after the run ended commands are rejected")


def resolved_inputs():
    """What a node's build is given: declared defaults filled in, declarations enforced, typos loud."""
    ports = {"n": Port("n", int, required=False, default=3), "x": Port("x", float, required=False, default=0.5),
             "mode": Port("mode", str, required=False, default="a", choices=("a", "b")), "need": Port("need", str),
             "many": Port("many", int, multi=True), "free": Port("free", str, required=False)}
    got = Inputs("T", ports, {"need": "v", "n": None, "x": 2, "many": [1]})
    check(got.n == 3 and got.mode == "a" and got.free is None and got.many == [1], "a missing or None input holds its declared default")
    check(got.x == 2.0 and isinstance(got.x, float), "a whole number given to a float port becomes a float")
    check(Inputs("T", ports, {"need": "v", "n": 0}).n == 0, "a valid falsy value is kept, not replaced by the default")
    check(Inputs("T", ports, {"need": "v"}).many == [], "an unwired multi port is an empty list")
    raises(AttributeError, lambda: got.nope, "reading an undeclared input fails", "no input 'nope'")
    raises(ValueError, lambda: Inputs("T", ports, {}), "a missing required input is refused", "need")
    raises(ValueError, lambda: Inputs("T", ports, {"need": "v", "mode": "c"}), "a value outside the choices is refused", "mode")
    raises(TypeError, lambda: Inputs("T", ports, {"need": "v", "many": 1}), "a multi port must arrive as a list", "list")
    check(Inputs("T", ports, {"need": "v", "extra": 7})["extra"] == 7, "inputs that only a dynamic node declares are kept as given")

    def old_style():
        class Legacy(Node):
            OUTPUTS = {"x": Port("x", int)}

            def make(self, inp): return {"x": 1}  # noqa: E704
            def build(self, **inputs): return {"x": 1}  # noqa: E704
    raises(TypeError, old_style, "a node that overrides build is refused at import", "make")


if __name__ == "__main__":
    run(declarations, document, schedule, validation, running, events, settings_checks, dynamic_and_catalog, named_tasks, displays, actions, resolved_inputs)
