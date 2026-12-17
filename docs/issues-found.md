# Issues found while auditing (suspicious things, not yet fixed)

Found by reading source during the test audit ([`internals/test-audit.md`](internals/test-audit.md)). Small problems are fixed on the spot and only noted in the audit row; what lands here is what needs a decision, a bigger change, or a measurement. Each entry: where, what looks wrong, why it matters, how sure (read / reproduced), and what would settle it. Remove an entry when it is fixed or refuted, and say which in the commit.

| # | where | what | sure | settles it |
|---|---|---|---|---|
| 1 | `tests/browser/check_editor.py` `live_preview`, `frontend/js/board/displays.js` `imageDisplay` | On current main the check "live pictures and the finished image are shown by one and the same picture element" sees 2 elements (`images == 2`); it also failed with the browser-test changes stashed, so it is not from them. `imageDisplay` keeps one `<img>` for a single picture (`showOne`), so either the card's preview display is rebuilt during a run (node card re-render) or the check's observer (`SEEN`, which keeps the first `.g2-preview img` it meets) counts a short-lived element. | not sure which; the check passed in a later full run (72/72) with no change to this code, so it is timing-dependent | on the card or the tiny profile: log `img` identity at each `update()` during a run of the tiny image graph |

