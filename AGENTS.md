# Rules for AI agents working in this repository

## What matters
1. **Do not "overtest".** Tests usage should have sense. Don't run them when unnecessary (for example, after docs edit) 
2. **Do not simplify the goals.** Good result after a long time wins over fast simple solutions without much future.
3. **OOP approach is recommended.** Avoid any "spaghetti code". Separeted functional independent classes is a better 
   approach if you know what you are doing. Medium efforts in this direction.

4. **The previous implementation is good.** `archive/old-trees/`, `archive/old-documentation/`, `backend/` and `docs/` hold a polished,
   hardware-tested system (memory levers, B580 findings, known issues). Only its structure was messy. Before
   writing or "investigating" anything performance- or memory-related, read what the old code and `docs/` already
   say, and port that knowledge; do not rediscover it by testing again.
5. **Docs stay true.** `docs/status.md` is the one place that says what is built; read it first and change it in the same commit that builds,
   removes or verifies something. Finished plans go to `archive/`; do not leave "proposal" pages beside working code.
6. **A change must improve the result.** Every change has to be a real step up in quality: better training or generation results, less memory, or a cleaner structure. What is not, is
   claimed trash and removed. Do not bolt a feature onto a badly designed option, field or class so that it "works"; first fix the design (a separate template, a separate class) and then add the
   feature to it. "It passes its tests" is not the proof: say what was compared with what (a graph against the command line's graph, a result against the previous one) and what was not checked.

## Tests: keep it clean
- Remove what is already useles or have almost no value. Don't be "sentimental" about it.
- It's recommended to group tests somehow, or at least write purpose of a test in docstring at top.
- Do your best even if it's already a mess. Step by step situation will improve.

## Code and comments
- Comments explain a non-obvious *why*. No history ("moved from"), no measurements, no incident stories in code.
  Use appropriate doc files instead.
- Keep names honest and short; fix a bad name now, not later.

## If you have no access to XPU (sandbox case)
- Check, do not assume: `python -c "import torch; print(torch.xpu.is_available())"`. "Not checked here" and "needs a GPU" in the docs were written in a cloud
  sandbox without a card; they say what that session could not run, not what your machine can. On a machine with the card, run it and report the numbers.
- You can rely on user to help you with testing. Add items which need to be tested in summary.
- (For Claude specifically) At most one sub-agent at a time. User have about 100k tokens per 5 hours. Do not burn them 
  on tests, re-reading, or long reports.

## Code unification (standing owner instruction, 2026-12-21)
- **Read `ACTIVE_TASK.md` first in every session.** It holds the region list, the plan and the progress of the current unification work.
- **The goal is code usage and code structure, not shorter files or documents.** Size is never a success criterion.
- **Similar objects that work in different ways are a failure.** Two or more objects with the same job must share one general class. Method: find the similar objects,
  write down their common traits, build one general class that fits them all, decide where it belongs (move files and packages if that makes the structure cleaner),
  and change every object to use it instead of its own implementation. Do not leave the old implementations beside the new class.
- **Work from the deepest level of the hierarchy upwards.** Fix everything a package depends on before the packages that depend on it.
- **Do not guess.** Collect the information first (use code-mapping tools: import graph, class hierarchy, duplicate and similarity reports), then change. If the information is too big,
  reduce it (per package, per region) instead of reading everything.
- **Work in regions** (small, logically connected chunks of code), one per line in `ACTIVE_TASK.md`. Log what is done and what is left while a region is in progress; when it is
  finished delete its progress notes and mark the region completed. Task-specific notes belong in `ACTIVE_TASK.md`, durable rules here.
- **For a long task, think of three different ways to do it first and choose the best**; it saves more time than it costs.
- **The standard is a teacher's example**: the code should show how good code looks (one honest abstraction per job, honest names, no parallel implementations).
