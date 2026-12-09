"""The Caption images dialog of the Datasets page (TESTING 117, front half): it asks for a model folder, starts the server's caption graph as a run, follows it, and
says why a run that cannot work failed (on the fake card of this profile no model can load). The models themselves are not run here.
A real server and Chromium.

    python -m tests.browser.check_captions
"""

from __future__ import annotations

from tests.support import check
from . import fixtures
from .server import TestServer
from .session import Chromium


def caption_dialog(server, browser, dataset):
    """The Caption images dialog: it asks for a model folder, starts the server's caption graph as a run, follows it, and says why a run that cannot work failed
    (on the fake card of this profile no model can load). The models themselves are not run here."""
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{dataset}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.click('button:has-text("Caption images")')
    page.page.wait_for_selector("dialog.dlg[open]", timeout=5000)
    page.page.fill('input[aria-label="Tagger folder"]', "")
    page.page.fill('input[aria-label="Describer folder"]', "")
    page.page.click('dialog.dlg[open] button:has-text("Caption")')
    check("folder" in page.text("dialog.dlg[open] .imp-status"), f"with no model folder it says what is missing ({page.text('dialog.dlg[open] .imp-status')!r})")
    page.page.fill('input[aria-label="Tagger folder"]', str(server.home / "no-such-model"))
    page.page.click('dialog.dlg[open] button:has-text("Caption")')
    told = page.wait_text("dialog.dlg[open] .imp-status", "Failed:", 120000)
    reason = page.text("dialog.dlg[open] .imp-status")
    check(told and len(reason) > len("Failed: "), f"a run that cannot work ends as a failed run with its reason ({reason!r})")
    runs = server.api("GET", "/api/v1/graphs/executions?limit=5")["executions"]
    check(any(r.get("name") == f"Caption {dataset}" and r["status"] == "error" for r in runs), f"the run is in the list under its name ({[(r.get('name'), r['status']) for r in runs]})")
    page.page.click('dialog.dlg[open] button:has-text("Close")')
    page.page.wait_for_selector(".imp-pill.bad:not([hidden])", state="attached", timeout=3000)
    check(page.visible(".imp-pill.bad:not([hidden])"), "the failure stays as a pill in the page header")


def export_dialog(server, browser, dataset):
    """The Export for kohya dialog writes the dataset where asked and says what it wrote; a second export into the same folder is refused."""
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{dataset}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.click('button:has-text("Export for kohya")')
    page.page.wait_for_selector("dialog.dlg[open]", timeout=5000)
    target = server.home / "kohya-out"
    page.page.fill('input[aria-label="Output folder"]', str(target))
    page.page.click('dialog.dlg[open] button:has-text("Export")')
    told = page.wait_text("dialog.dlg[open] .imp-status", "written to", 20000)
    check(told and (target / "dataset.toml").exists(),
          f"the dialog says what it wrote and the files are there ({page.text('dialog.dlg[open] .imp-status')!r})")
    page.page.click('dialog.dlg[open] button:has-text("Export")')
    check(page.wait_text("dialog.dlg[open] .imp-status", "not empty", 20000), "a second export into the same folder is refused with a reason")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        dataset = fixtures.toy_dataset(server.home)
        try:
            caption_dialog(server, browser, dataset)
            export_dialog(server, browser, dataset)
        except Exception as error:  # noqa: BLE001
            check(False, f"caption_dialog stopped: {type(error).__name__}: {str(error)[:300]}")
        problems = [p for p in browser.problems() if not any(code in p for code in ("409", "422", "400 (Bad"))]
        check(not problems, "no script errors or server errors" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
