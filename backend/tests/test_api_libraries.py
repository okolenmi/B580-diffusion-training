"""The Datasets API over image libraries: create/delete, folder import with progress, paging and search, caption edits,
sets, thumbnails and the error envelope. Real composition root, real files. Run directly: python backend/tests/test_api_libraries.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PIL import Image

from backend.bootstrap import build_container
from backend.config import Settings
from backend.presentation.app import create_app
from backend.tests.support import asgi_request, check, finish, wait_until


def main() -> None:
    root = Path(tempfile.mkdtemp())
    pics = root / "pics"
    pics.mkdir()
    for n in range(4):
        Image.new("RGB", (90 + n, 70), (n * 50, 20, 20)).save(pics / f"p{n}.png")
        (pics / f"p{n}.txt").write_text(f"a cat, n{n}")
    app = create_app(build_container(Settings(project_root=root, db_path=root / "b.db")).services)

    def call(path: str, method: str = "GET", body: dict | None = None):
        status, _, payload = asgi_request(app, "/api/v1/datasets" + path, method=method, json_body=body)
        return status, payload

    status, made = call("", "POST", {"name": "mine"})
    check(status == 201 and made["images"] == 0 and made["sets"] == {"all": 0}, "a dataset is created empty")
    check(call("", "POST", {"name": "mine"})[0] == 409, "the same name twice is a conflict")
    check(call("", "POST", {"name": "../x"})[0] == 422, "a name that is not a plain folder name is refused")
    check(call("/ghost/images")[0] == 404, "an unknown dataset is a 404")

    status, job = call("/mine/imports", "POST", {"folder": str(pics)})
    check(status == 202 and job["state"] in ("running", "succeeded"), "an import starts in the background")
    def latest_import() -> dict:
        return call("/mine/imports")[1]["imports"][0]

    wait_until(lambda: latest_import()["state"] != "running", timeout=30)
    latest = latest_import()
    check(latest["state"] == "succeeded" and latest["added"] == 4 and latest["total"] == 4, "the import finishes and reports what it added")
    check(call("/mine/imports", "POST", {"folder": str(root / "nowhere")})[0] == 422, "a folder that does not exist is refused")

    status, page = call("/mine/images?limit=2")
    check(status == 200 and page["total"] == 4 and len(page["items"]) == 2, "images come in pages with a total")
    check(call("/mine/images?q=n2")[1]["total"] == 1, "search matches captions")
    image_id = page["items"][0]["id"]
    check(page["items"][0]["sets"] == [], "an image lists its sets")
    check(call("")[1]["datasets"][0]["channels"] == ["text"], "sidecar files make the dataset's channels")
    for name in ("tags", "desc"):
        call("/mine/channels", "POST", {"action": "add", "channel": name})
    check(call("/mine/images?missing=tags")[1]["total"] == 4 and call("/mine/images?missing=text")[1]["total"] == 0, "missing narrows to images without that caption")
    check(call("/mine/images?missing=nope")[0] == 422, "a missing filter on an unknown channel is refused")
    shapes = call("/mine/image-shapes?q=n2")[1]
    check(shapes["ids"] == [i["id"] for i in call("/mine/images?q=n2")[1]["items"]] and len(shapes["ratios"]) == 1 and shapes["ratios"][0] > 0,
          "the shapes route follows the same filters and carries a ratio for each id")
    everything = call("/mine/image-shapes")[1]["ids"]
    looked = call("/mine/images/lookup", "POST", {"ids": [*reversed(everything), "deadbeef"]})[1]["items"]
    check([i["id"] for i in looked] == everything[::-1] and looked[0]["captions"] is not None, "a lookup gives the images in the order asked and leaves out unknown ids")
    check(call("/mine/images/lookup", "POST", {"ids": ["x"] * 301})[0] == 422, "a lookup is capped")
    status, rep = call("/mine/report")
    check(status == 200 and rep["images"] == 4 and rep["distinct_captions"] == 4 and rep["empty_captions"] == [], "the report describes the dataset")
    check(call("/mine/report?channel=No+Good")[0] == 422, "a report on a malformed channel name is refused")
    covers = call("")[1]["datasets"][0]["covers"]
    check(len(covers) == 4 and call("")[1]["datasets"][0]["orientation"]["landscape"] == 4, "the list carries cover ids and orientation")
    status, _, body = asgi_request(app, f"/api/v1/datasets/mine/images/{image_id}/file?thumb=32")
    check(status == 200, "a thumbnail is served by image id")
    check(asgi_request(app, "/api/v1/datasets/mine/images/deadbeef/file")[0] == 404, "an unknown image id is a 404, never a path")

    check(call("/mine/captions", "POST", {"mode": "prepend", "text": "trigger"}) == (200, {"changed": 4}), "a caption edit without ids applies to everything selected by set and search")
    check(call("/mine/captions", "POST", {"mode": "nonsense"})[0] == 422, "an unknown edit kind is refused")
    check(call("/mine/captions", "POST", {"missing": "text", "mode": "set", "text": "x"}) == (200, {"changed": 0}), "an edit follows the missing-caption filter of the view")
    two = call("/mine/image-shapes")[1]["ids"][:2]
    check(call("/mine/scope", "POST", {"ids": [*two, "gone"]}) == (200, {"images": 2, "uncaptioned": {"text": 0, "tags": 2, "desc": 2}}), "a scope says how many images it holds and what they lack")
    check(call("/mine/scope", "POST", {"set": "all", "q": "", "query": "n2"})[1]["images"] == 1, "a scope without ids follows the set and search")
    check(call("/mine/scope", "POST", {"missing": "nope"})[0] == 422, "a scope with an unknown channel is refused")
    picked = call("/mine/export/kohya", "POST", {"folder": str(root / "two"), "ids": two})
    check(picked[0] == 200 and picked[1]["images"] == 2, f"an export can write just the chosen images ({picked})")
    out = root / "kohya"
    status, done = call("/mine/export/kohya", "POST", {"folder": str(out), "name": "set", "repeats": 3, "channel": "text"})
    written = sorted(p.name for p in (out / "3_set").iterdir())
    check(status == 200 and done["images"] == 4 and len(written) == 8 and len([n for n in written if n.endswith(".txt")]) == 4 and (out / "dataset.toml").exists(),
          f"an export writes each image with its caption file and a dataset config ({status} {written})")
    check(call("/mine/export/kohya", "POST", {"folder": str(out), "name": "set", "repeats": 3})[0] == 422, "an export never writes into a folder that is in use")
    check(call("/mine/export/kohya", "POST", {"folder": str(root / "k2"), "channel": "nope"})[0] == 422, "an export of an unknown channel is refused")
    check(call("/mine/ranges", "POST", {"ids": [image_id], "low": 0.0, "high": 0.7}) == (200, {"changed": 1}), "an image gets a noise range")
    check(next(i for i in call("/mine/images")[1]["items"] if i["id"] == image_id)["range"] == [0.0, 0.7], "the page shows the range")
    noise = call("")[1]["datasets"][0]["noise"]
    check(noise["ranged"] == 1 and noise["images"] == 4 and len(noise["bins"]) == 20 and noise["bins"][0] == 4 and noise["bins"][-1] == 3, f"the dataset's coverage counts the ranged image ({noise})")
    check(call("/mine/ranges", "POST", {"ids": [image_id], "low": 0.8, "high": 0.3})[0] == 422 and call("/mine/ranges", "POST", {"ids": [image_id], "low": 2})[0] == 422,
          "an inverted or out-of-scale range is refused")
    check(call("/mine/ranges", "POST", {"ids": [image_id]})[0] == 200 and call("")[1]["datasets"][0]["noise"]["ranged"] == 0, "no bounds takes the range away")
    check(call("/mine/sets", "POST", {"name": "pick", "ids": [image_id]})[1]["members"] == 1, "a set is made from chosen images")
    summary = call("")[1]["datasets"][0]
    check(summary["sets"] == {"all": 4, "pick": 1} and summary["channels"] == ["text", "tags", "desc"] and summary["captioned"] == {"text": 4},
          "the list carries counts per set and the dataset's channels")
    status, done = call("/mine/channels", "POST", {"action": "rename", "channel": "desc", "to": "mood"})
    check(status == 200 and done == {"channels": ["text", "tags", "mood"], "captions_removed": 0}, f"a channel is renamed in place ({done})")
    check(call("/mine/channels", "POST", {"action": "rename", "channel": "mood", "to": "text"})[0] == 422 and call("/mine/channels", "POST", {"action": "add", "channel": "No Good"})[0] == 422,
          "a taken or malformed channel name is refused")
    status, _, listed = asgi_request(app, "/api/v1/catalog/channels?dataset=mine&dataset=ghost")
    check(status == 200 and listed == {"names": ["text", "tags", "mood"]}, f"the catalog lists the channels of the datasets named ({status} {listed})")
    status, done = call("/mine/channels", "POST", {"action": "delete", "channel": "text"})
    check(status == 200 and done == {"channels": ["tags", "mood"], "captions_removed": 4}, f"deleting a channel takes its captions with it ({done})")
    check(call("/mine/sets/all", "DELETE")[0] == 422, "the all set cannot be deleted")
    check(call("/mine/sets/pick", "DELETE")[0] == 204, "a set can be deleted")
    check(call("/mine/images/remove", "POST", {"ids": [image_id]})[1]["removed"] == 1 and call("/mine/images")[1]["total"] == 3, "an image can be removed from the dataset")
    check(call("/mine/health") == (200, {"problems": []}), "a dataset whose files are all there has nothing to mend")
    (root / "moved").mkdir()
    gone = next(i for i in call("/mine/images")[1]["items"])
    Path(gone["path"]).rename(root / "moved" / "elsewhere.png")
    found = call("/mine/health")[1]["problems"]
    check([(f["area"], f["kind"], f["fixes"]) for f in found] == [("images", "missing_file", ["relink", "remove"])], f"a moved picture is reported with what can be done ({found})")
    check(call("/mine/health/repair", "POST", {"action": "explode"})[0] == 422 and call("/ghost/health")[0] == 404, "an unknown action or dataset is refused")
    status, done = call("/mine/health/repair", "POST", {"action": "relink", "keys": [found[0]["key"]], "folder": str(root / "moved")})
    check(status == 200 and done == {"fixed": 1, "failed": []} and call("/mine/health?deep=true")[1]["problems"] == [], f"it is found again by its content ({done})")
    (root / "moved" / "elsewhere.png").rename(gone["path"])
    check(call("/mine", "DELETE")[0] == 204 and call("")[1]["datasets"] == [] and (pics / "p0.png").is_file(), "deleting a dataset keeps the image files")
    finish()


if __name__ == "__main__":
    main()
