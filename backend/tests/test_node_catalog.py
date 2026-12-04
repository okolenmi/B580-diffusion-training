"""Node catalog endpoints over the new node tree (docs/contracts/catalog.md and resolve.md).

Real composition root: the catalog is the document ``graph`` builds, and a resolve answers with the
shape the node declares. Run directly: python backend/tests/test_node_catalog.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.bootstrap import build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish

root = Path(tempfile.mkdtemp(prefix="backend-node-catalog-"))
app = create_app(build_container(Settings(project_root=root, db_path=root / "backend.db")).services)

status, _, doc = asgi_request(app, "/api/v1/catalog")
check(status == 200 and doc["catalog_format"] == 1, "the catalog is served in the contract's format")
names = {node["class_name"] for node in doc["nodes"]}
check({"LoadModelNode", "DiffusionTrainerNode", "InjectAdapterNode"} <= names, f"the nodes of the new tree are listed ({len(names)} classes)")
check(doc["load_errors"] == [], f"no module failed to load ({doc['load_errors']})")
check(any(f["id"] == "sdxl" for f in doc["families"]) and doc["settings"], "families and settings are part of the catalog")
trainer = next(n for n in doc["nodes"] if n["class_name"] == "DiffusionTrainerNode")
check(all("type_mro" in p and "group" in p for p in trainer["inputs"]) and trainer["groups"], "ports carry the type chain and their group")

status, _, again = asgi_request(app, "/api/v1/catalog")
check(status == 200 and again == doc, "a second request returns the same document")
status, _, fresh = asgi_request(app, "/api/v1/catalog?refresh=true")
check(status == 200 and {n["class_name"] for n in fresh["nodes"]} == names, "a refresh scans again and finds the same classes")

status, _, shape = asgi_request(app, "/api/v1/graphs/nodes/LoadModelNode/resolve", method="POST", json_body={"params": {"scope": "checkpoints", "file": "nothing.safetensors"}})
check(status == 200 and shape["state"] in ("error", "needs_choice", "ready") and "inputs" in shape and "outputs" in shape,
      f"a resolve answers with a state and a shape ({shape.get('state')}: {shape.get('message')})")
status, _, shape = asgi_request(app, "/api/v1/graphs/nodes/InjectAdapterNode/resolve", method="POST", json_body={"params": {}})
check(status == 200 and shape["state"] == "ready", "a node with a static shape resolves to ready")
status, _, body = asgi_request(app, "/api/v1/graphs/nodes/NoSuchNode/resolve", method="POST", json_body={"params": {}})
check(status == 404 and body["error"]["code"] == "node_class_not_found", "an unknown class is a 404 in the one error envelope")

status, _, files = asgi_request(app, "/api/v1/catalog/models/checkpoints")
check(status == 200 and files["scope"] == "checkpoints" and isinstance(files["files"], list), "the model picker lists a scope's files")
status, _, files = asgi_request(app, "/api/v1/catalog/models/nowhere")
check(status == 200 and files["files"] == [], "a scope the machine lacks lists nothing")


status, _, libs = asgi_request(app, "/api/v1/catalog/libraries")
check(status == 200 and libs["names"] == [], "the dataset picker lists nothing on a machine without a datasets folder")
with tempfile.TemporaryDirectory() as folders:
    base = Path(folders)
    for name, marker in (("mine", "library.sqlite"), ("trajectories", "metadata.db")):
        (base / "datasets" / name).mkdir(parents=True)
        (base / "datasets" / name / marker).write_bytes(b"")
    from backend.infrastructure.graph.contract_catalog import ContractNodeCatalog, model_environment
    seen = ContractNodeCatalog(environment=lambda: model_environment(base, base, base / "datasets")).image_libraries()
    check(seen == ["mine"], "the dataset picker lists what the nodes can open (image libraries), not the page's trajectory datasets")

status, _, listed = asgi_request(app, "/api/v1/starters")
starter = listed["starters"][0] if status == 200 and listed["starters"] else {}
check(starter.get("name") == "sdxl-lora" and {"model", "dataset", "output"} <= {o["name"] for o in starter.get("options", []) if o["required"]}, "a starter lists its options, three of them required")
status, _, built = asgi_request(app, "/api/v1/starters/sdxl-lora", method="POST", json_body={"options": {"model": "m.safetensors", "dataset": "d", "output": "/tmp/o", "steps": 50, "rank": 8}})
check(status == 200 and built["format"] == 3 and any(n["class_name"] == "DiffusionTrainerNode" for n in built["nodes"]), "a starter builds a format-3 document")
status, _, _ = asgi_request(app, "/api/v1/starters/sdxl-lora", method="POST", json_body={"options": {"steps": 50}})
check(status == 422, "missing model, dataset and output are refused")
status, _, _ = asgi_request(app, "/api/v1/starters/sdxl-lora", method="POST", json_body={"options": {"model": "m", "dataset": "d", "output": "o", "warp": 1}})
check(status == 422, "an option the form does not have is refused")
status, _, best = asgi_request(app, "/api/v1/starters/sdxl-lora-best", method="POST", json_body={"options": {"model": "m", "dataset": "d", "output": "o", "lr": 2e-4, "schedule": "constant"}})
kinds = {a["kind"] for n in best["nodes"] for a in n.get("addons", [])} if status == 200 else set()
check(status == 200 and {"RegionLadderAddon", "WarmupAddon", "AlignedInitAddon", "GradientPolicyAddon"} <= kinds, "the best-so-far starter puts its addons into the graph")
status, _, plain = asgi_request(app, "/api/v1/starters/sdxl-lora", method="POST", json_body={"options": {"model": "m", "dataset": "d", "output": "o"}})
check(status == 200 and not {"RegionLadderAddon", "AlignedInitAddon"} & {a["kind"] for n in plain["nodes"] for a in n.get("addons", [])}, "the plain starter has none of them")
status, _, _ = asgi_request(app, "/api/v1/starters/sdxl-lora", method="POST", json_body={"options": {"model": "m", "dataset": "d", "output": "o", "schedule": "linear"}})
check(status == 422, "a schedule the starter does not have is refused, not a server error")
status, _, listed = asgi_request(app, "/api/v1/starters")
by_name = {s["name"]: s for s in listed["starters"]}
shown = {o["name"]: o.get("default") for o in by_name["sdxl-lora-best"]["options"]}
check(shown.get("regions") == 3 and shown.get("warmup") == 50 and shown.get("aligned_init") == 4 and shown.get("lora_plus") == 4.0 and "regions" not in {o["name"] for o in by_name["sdxl-lora"]["options"]},
      "the best-so-far form shows the values it builds with, the plain form has no such fields")
check("linear" not in next(o for o in by_name["sdxl-lora"]["options"] if o["name"] == "schedule")["choices"], "the form lists only the schedules that exist")
check("anima-image" in by_name and [o["name"] for o in by_name["anima-image"]["options"]][:3] == ["model", "text_encoder", "vae"], "the Anima image starter is offered with its three model pickers first")
status, _, built = asgi_request(app, "/api/v1/starters/anima-image", method="POST", json_body={"options": {"model": "d", "text_encoder": "q", "vae": "v", "output": "o"}})
check(status == 200 and built["nodes"], "and builds from the form")
status, _, _ = asgi_request(app, "/api/v1/starters/none", method="POST", json_body={"options": {}})
check(status == 404, "an unknown starter is a 404")

finish()
