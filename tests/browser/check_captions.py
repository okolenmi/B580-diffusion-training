"""Captions: the dialogs of the Datasets page that act on images, which images they act on, and a dataset's caption channels on that page and in the editor. The Caption images dialog (TESTING 117, front half) asks for a model folder,
starts the server's caption graph as a run, follows it, and says why a run that cannot work failed (on the fake card of this profile no model can load); the models
themselves are not run here. Export writes what was chosen.
A real server and Chromium.

    python -m tests.browser.check_captions
"""

from __future__ import annotations

from tests.support import check
from . import fixtures
from .server import TestServer
from .check_editor import app_in_editor
from .session import Chromium


def caption_dialog(server, browser, dataset):
    """The Caption images dialog: captioners are added, edited and saved there; each step picks one and a channel; Caption starts the server's graph as a run, follows
    it, and says why a run that cannot work failed (on the fake card of this profile no model can load). The models themselves are not run here."""
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    p = page.page
    p.click(f'a.ds-card[href$="{dataset}"]')
    p.wait_for_selector(".tile", timeout=10000)
    p.click('button:has-text("Caption images")')
    p.wait_for_selector('dialog.dlg[open] .cap-steps p', timeout=5000)
    main = "dialog.dlg[open]:has(.cap-steps)"
    p.click(f'{main} .btn-start')
    check("captioner" in page.text(f"{main} .dlg-status"), f"with no captioner it says to add one ({page.text(main + ' .dlg-status')!r})")

    form = "dialog.dlg[open]:has(.cap-settings)"
    book = "dialog.dlg[open]:has(.cap-book)"
    p.click(f'{main} button:has-text("Add a captioner")')
    p.wait_for_selector(f"{form} .cap-settings .field", timeout=5000)
    kinds = p.locator(f'{form} select[aria-label="Model type"] option').all_inner_texts()
    check(sorted(kinds) == ["BLIP caption", "Camie tagger", "JoyCaption Beta One", "Kagami-24k tagger", "PixAI tagger", "WD tagger"],
          f"every supported model can be added ({kinds})")
    p.select_option(f'{form} select[aria-label="Model type"]', "WdTaggerNode")
    check(not p.locator(f'{form} .field:has-text("Threshold")').count(), "what is tuned at each captioning is not part of the saved model")
    p.fill(f'{form} input[aria-label="Captioner name"]', "my tagger")
    p.click(f'{form} button:has-text("Save")')
    check(page.wait_text(f"{form} .dlg-status", "folder", 5000), f"a captioner without its model folder is not saved ({page.text(form + ' .dlg-status')!r})")
    folder = str(server.home / "no-such-model")
    p.fill(f'{form} .cap-settings label:has-text("Folder") input', folder)
    p.click(f'{form} button:has-text("Save")')
    p.wait_for_selector(f'{main} .cap-step select[aria-label="Captioner"]', timeout=5000)
    saved = server.api("GET", "/api/v1/captioners")["captioners"]
    check(saved == [{"name": "my tagger", "node": "WdTaggerNode", "params": {"folder": folder}}], f"the captioner is kept on the server ({saved})")
    check(not p.locator(f'{main} .cap-step button').count(), "with one captioner there is nothing to remove from the run")
    p.select_option(f'{main} .cap-step select[aria-label="Captioner"]', "")
    p.wait_for_selector(f"{book} .cap-saved", timeout=5000)
    check("my tagger" in page.text(book) and "WD tagger" in page.text(book), f"the list offers a window that shows every captioner ({page.text(book)!r})")
    p.click(f'{book} .cap-saved button:has-text("Edit")')
    check(p.input_value(f'{form} input[aria-label="Captioner name"]') == "my tagger" and p.input_value(f'{form} .cap-settings label:has-text("Folder") input') == folder,
          "a saved captioner opens with its settings")
    p.click(f'{form} button:has-text("Close")')
    p.click(f'{book} button:has-text("Close")')

    channel = p.locator(f"{main} .cap-step .field:has-text('Writes into') select")
    offered = channel.locator("option").all_inner_texts()
    check(offered == ["(default: tags)", "text", "new channel…"], f"a step offers the dataset's channels and a new one ({offered})")
    channel.select_option("+new")
    p.fill("dialog.dlg-small[open] input", "booru")
    p.click('dialog.dlg-small[open] button:has-text("Use")')
    check(page.wait_text(f"{main} .cap-plan", "my tagger: all 6 will be captioned into booru", 5000), f"the plan says what the step will write ({page.text(main + ' .cap-plan')!r})")
    p.fill(f'{main} .cap-step .field:has-text("Threshold") input', "0.6")
    p.press(f'{main} .cap-step .field:has-text("Threshold") input', "Tab")
    p.click(f'{main} .btn-start')
    told = page.wait_text(f"{main} .dlg-status", "Failed:", 120000)
    reason = page.text(f"{main} .dlg-status")
    check(told and len(reason) > len("Failed: "), f"a run that cannot work ends as a failed run with its reason ({reason!r})")
    runs = server.api("GET", "/api/v1/graphs/executions?limit=5")["executions"]
    check(any(r.get("name") == f"Caption {dataset}" and r["status"] == "error" for r in runs), f"the run is in the list under its name ({[(r.get('name'), r['status']) for r in runs]})")
    p.click(f'{main} button:has-text("Close")')
    p.wait_for_selector(".job-pill.bad:not([hidden])", state="attached", timeout=3000)
    check(page.visible(".job-pill.bad:not([hidden])"), "the failure stays as a pill in the page header")
    p.reload()
    p.wait_for_selector(".tile", timeout=10000)
    p.click('button:has-text("Caption images")')
    p.wait_for_selector(f'{main} .cap-step', timeout=5000)
    check(channel.input_value() == "booru" and p.input_value(f'{main} .cap-step .field:has-text("Threshold") input') == "0.6",
          "the steps last run on a dataset are there again, with their options")
    server.api("PUT", "/api/v1/captioners/joy", {"node": "JoyCaptionNode", "params": {"folder": folder}})
    p.click(f'{main} button:has-text("Close")')
    p.click('button:has-text("Caption images")')
    p.wait_for_selector(f'{main} .cap-step', timeout=5000)
    p.select_option(f'{main} .cap-step select[aria-label="Captioner"]', "joy")
    field = lambda label: p.locator(f'{main} .cap-step .field:has(> span:text-is("{label}"))')
    check(field("Mode").count() and field("Length").count() and not field("Custom prompt").count() and not field("Threshold").count(),
          "another model shows its own options")
    p.click(f'{main} .cap-step summary:has-text("More options")')
    field("Extras").locator("button:has-text('no text')").click()
    check(field("Extras").locator("button[aria-pressed='true']").count() == 1, "an extra instruction is switched on by itself")
    p.screenshot(path="/tmp/caption_dialog.png")
    field("Mode").locator("select").select_option("custom")
    check(field("Custom prompt").count() and not field("Length").count() and not field("Extras").count(), "a custom prompt replaces the parts of the question")
    field("Mode").locator("select").select_option("descriptive")
    check(field("Extras").count(), "a folded group that was open stays open when the options are redrawn")
    p.click(f'{main} button:has-text("Fill another channel")')
    check(p.locator(f'{main} .cap-step').count() == 2, "a second captioner can fill another channel")
    p.click(f'{main} .cap-step >> nth=1 >> button[aria-label="Do not run this one"]')
    p.select_option(f'{main} .cap-step select[aria-label="Captioner"]', "")
    p.click(f'{book} .cap-saved:has-text("joy") button:has-text("Delete")')
    p.click('dialog.dlg-small[open] button:has-text("Delete")')
    p.wait_for_selector(f'{book} .cap-saved:has-text("joy")', state="detached", timeout=5000)
    p.click(f'{book} button:has-text("Close")')
    check(p.input_value(f'{main} .cap-step select[aria-label="Captioner"]') == "my tagger", "a deleted captioner leaves the run")


def selection_scope(server, browser, dataset):
    """With pictures selected, both dialogs work on those: the caption run is told their ids, and the export writes only them. Sets are made from the selection bar."""
    page = browser.new_page()
    page.goto(f"/datasets/{dataset}", settle_ms=1000)
    page.page.wait_for_selector(".tile", timeout=10000)
    tiles = page.page.locator(".tile")
    tiles.nth(1).locator(".tile-check").click()
    tiles.nth(2).locator(".tile-check").click()
    ids = [tiles.nth(n).get_attribute("data-id") for n in (1, 2)]
    check("2 of 6 selected" in page.text(".selbar"), f"the bar under the pictures counts the selection ({page.text('.selbar')!r})")

    page.page.click('.selbar button:has-text("Caption")')
    page.page.wait_for_selector("dialog.dlg[open] .cap-plan div", timeout=5000)
    check("Selected" in page.text("dialog.dlg[open] .seg-btn.active") and "my tagger: all 2 will be captioned into tags" in page.text("dialog.dlg[open] .cap-plan"),
          f"the caption dialog starts on the selection and says what it will write ({page.text('dialog.dlg[open] .cap-plan')!r})")
    page.page.click('dialog.dlg[open] .btn-start')
    page.wait_text("dialog.dlg[open] .dlg-status", "Failed:", 120000)
    newest = server.api("GET", "/api/v1/graphs/executions?limit=1")["executions"][0]
    graph = server.api("GET", f"/api/v1/graphs/executions/{newest['execution_id']}")["graph"]
    library = next(n for n in graph["nodes"] if n["class_name"] == "DatasetLibraryNode")
    check(sorted(str(library).count(i) for i in ids) == [1, 1], f"the run is told exactly the selected pictures ({library})")
    page.page.click('dialog.dlg[open] button:has-text("Close")')

    page.page.click('.selbar button:has-text("Export")')
    target = server.home / "kohya-picked"
    page.page.fill('input[aria-label="Output folder"]', str(target))
    page.page.click('dialog.dlg[open] button.btn-start:has-text("Export")')
    check(page.wait_text("dialog.dlg[open] .dlg-status", "2 pictures written", 20000), f"the export writes the two selected ({page.text('dialog.dlg[open] .dlg-status')!r})")
    page.page.click('dialog.dlg[open] button:has-text("Close")')

    page.page.click('.selbar button:has-text("Add to set")')
    page.page.click('.menu-item:has-text("New set")')
    page.page.fill("dialog.dlg-small[open] input", "pair")
    page.page.click('dialog.dlg-small[open] button:has-text("Add")')
    check(page.wait_text(".settabs", "pair", 10000), "a new set made from the selection shows as a tab")
    page.page.click('.settab:has-text("pair")')
    page.page.click('button[aria-label="Actions on set pair"]')
    page.page.click('.menu-item:has-text("Delete set")')
    page.page.click('dialog.dlg-small[open] button:has-text("Delete")')
    page.page.wait_for_selector(".settabs", state="hidden", timeout=10000)
    check(True, "and it is deleted from its tab")


def export_dialog(server, browser, dataset):
    """The Export for kohya dialog, from the dataset's menu, writes the dataset where asked and says what it wrote; a second export into the same folder is refused."""
    page = browser.new_page()
    page.goto("/datasets", settle_ms=1000)
    page.page.click(f'a.ds-card[href$="{dataset}"]')
    page.page.wait_for_selector(".tile", timeout=10000)
    page.page.click('button[aria-label="More actions"]')
    page.page.click('.menu-item:has-text("Export for kohya")')
    page.page.wait_for_selector("dialog.dlg[open]", timeout=5000)
    target = server.home / "kohya-out"
    page.page.fill('input[aria-label="Output folder"]', str(target))
    page.page.click('dialog.dlg[open] button.btn-start:has-text("Export")')
    told = page.wait_text("dialog.dlg[open] .dlg-status", "written to", 20000)
    check(told and (target / "dataset.toml").exists(),
          f"the dialog says what it wrote and the files are there ({page.text('dialog.dlg[open] .dlg-status')!r})")
    page.page.click('dialog.dlg[open] button.btn-start:has-text("Export")')
    check(page.wait_text("dialog.dlg[open] .dlg-status", "not empty", 20000), "a second export into the same folder is refused with a reason")


def caption_channels(server, browser, dataset):
    """A dataset's own caption channels on its page: add one, write in it, rename and delete it; the switch, the filter and the tiles follow."""
    page = browser.new_page()
    page.goto(f"/datasets/{dataset}", settle_ms=1000)
    p = page.page
    p.wait_for_selector(".tile", timeout=10000)
    shown = lambda: p.locator(".ds-toolbar .channels .seg-btn").all_inner_texts()
    filters = lambda: p.locator('select[aria-label="Caption filter"] option').all_inner_texts()
    check(shown() == ["text"] and filters() == ["Any captions", "Without text caption"], f"a dataset shows the channels it has ({shown()}, {filters()})")
    manage = lambda item: (p.click('.ds-toolbar button[aria-label="Caption channels"]'), p.click(f'.menu-item:has-text("{item}")'))
    p.locator(".tile").first.click()
    manage("Add channel")
    p.fill("dialog.dlg-small[open] input", "mood")
    p.click('dialog.dlg-small[open] button:has-text("Add")')
    p.wait_for_selector('.ds-toolbar .seg-btn.active:has-text("mood")', timeout=5000)
    check(shown() == ["text", "mood"] and "Without mood caption" in filters(), f"an added channel is shown and chosen ({shown()})")
    p.locator(".tile").first.click()
    p.fill("textarea.ip-caption", "calm evening")
    p.click(".ip-name")
    page.wait_text(".ip-status", "Saved", 5000)
    first = p.locator(".tile").first.get_attribute("data-id")
    stored = lambda: next(i for i in server.api("GET", f"/api/v1/datasets/{dataset}/images?limit=50")["items"] if i["id"] == first)["captions"]
    server.wait_for("the caption to be stored", lambda: stored().get("mood") == "calm evening", 10)
    check(p.locator(".tile").first.locator(".tile-dots i").count() == 2, "a tile has a dot for each channel")
    manage("Rename mood")
    p.fill("dialog.dlg-small[open] input", "feel")
    p.click('dialog.dlg-small[open] button:has-text("Rename")')
    p.wait_for_selector('.ds-toolbar .seg-btn.active:has-text("feel")', timeout=5000)
    check(stored().get("feel") == "calm evening" and "mood" not in stored(), f"a renamed channel keeps its captions ({stored()})")
    manage("Delete feel")
    check("1 caption will be removed" in page.text("dialog.dlg-small[open]"), f"deleting says what goes with it ({page.text('dialog.dlg-small[open]')!r})")
    p.click('dialog.dlg-small[open] button:has-text("Delete")')
    p.wait_for_selector('.ds-toolbar .seg-btn:has-text("feel")', state="detached", timeout=5000)
    check(shown() == ["text"] and "feel" not in stored() and "Without feel caption" not in filters(), f"the deleted channel is gone everywhere ({shown()})")
    p.locator(".tile").first.click(modifiers=["Control"])  # nothing selected: the dataset's own panel, which lists the channels
    p.click('button.link:has-text("Add a channel")')
    p.fill("dialog.dlg-small[open] input", "scrap")
    p.click('dialog.dlg-small[open] button:has-text("Add")')
    p.click('.ov-row button[aria-label="Rename or delete scrap"]')
    p.click('.menu-item:has-text("Delete scrap")')
    p.click('dialog.dlg-small[open] button:has-text("Delete")')
    p.wait_for_selector('.ov-row button[aria-label="Rename or delete scrap"]', state="detached", timeout=5000)
    check(shown() == ["text"], f"a channel is deleted from its own row in the dataset's panel ({shown()})")


def channel_pickers(server, browser, dataset):
    """In the editor a channel picker offers the channels of the dataset its wires come from, follows a change of dataset, and can name a new channel."""
    other = fixtures.shaped_dataset(server.home, "other", [(64, 64)] * 2)
    server.api("POST", f"/api/v1/datasets/{other}/channels", {"action": "add", "channel": "mood"})
    graph = {"format": 3, "nodes": [
        {"uid": "n_libraa", "class_name": "DatasetLibraryNode", "params": {"dataset": dataset}, "layout": {"x": 40, "y": 40}},
        {"uid": "n_captaa", "class_name": "CaptionsNode", "layout": {"x": 420, "y": 40}}],
        "edges": [{"from_node": "n_libraa", "from_port": "dataset", "to_node": "n_captaa", "to_port": "dataset"}]}
    page = app_in_editor(server, browser, "channels", graph)
    p = page.page
    picker = p.locator("#g2-canvas .g2-node[data-uid='n_captaa'] .g2-row[data-port='channel'] select")
    offered = lambda: picker.locator("option").all_inner_texts()[1:]
    server.wait_for("the channels of the wired dataset", lambda: offered() == ["text"], 10)
    check(True, "the prompts node offers the channels of the dataset wired into it")
    p.locator("#g2-canvas .g2-node[data-uid='n_libraa'] .g2-row[data-port='dataset'] select").select_option(other)
    server.wait_for("the other dataset's channels", lambda: offered() == ["mood"], 10)
    check(True, "choosing another dataset upstream redraws the pickers down the wire")
    required = p.locator("#g2-canvas .g2-node[data-uid='n_libraa'] .g2-row[data-port='caption_required']")
    if not required.count():
        p.click("#g2-canvas .g2-node[data-uid='n_libraa'] .g2-advanced")
    required.locator("button:has-text('mood')").click()
    check(required.locator("button:has-text('mood')").get_attribute("aria-pressed") == "true", "the required channels are chosen by name")


def main() -> None:
    with TestServer() as server, Chromium(server.url) as browser:
        dataset = fixtures.toy_dataset(server.home)
        try:
            caption_dialog(server, browser, dataset)
            selection_scope(server, browser, dataset)
            export_dialog(server, browser, dataset)
            channel_pickers(server, browser, dataset)
            caption_channels(server, browser, dataset)
        except Exception as error:  # noqa: BLE001
            check(False, f"caption_dialog stopped: {type(error).__name__}: {str(error)[:300]}")
        problems = [p for p in browser.problems() if not any(code in p for code in ("409", "422", "400 (Bad"))]
        check(not problems, "no script errors or server errors" + (f": {problems[:4]}" if problems else ""))


if __name__ == "__main__":
    from tests.support import finish
    main()
    finish()
