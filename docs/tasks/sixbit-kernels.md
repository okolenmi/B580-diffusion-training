# Task: 6-bit weight kernels on the Arc card

Work order for a local coding model (OpenCode) running on the owner's machine, with the B580 present. The owner reviews every step.
When all parts are accepted, move this file to `archive/` and fix `docs/status.md` (see "Closing").

## 0. Read this first

You are doing the part of a feature that needs the card. The part that does not (the format, the torch reference, the layer, the conversion pass,
the tests) is already built and tested; **do not rewrite it**. Your job is to make it fast on the Arc GPU.

Why the feature exists: the project will caption its datasets with an 8-billion-parameter vision-language model (JoyCaption). In bf16 it is
17 GB; the card has 12 GB. Stored as 6-bit codes the linear layers take about 5.7 GB (the embeddings and the vision tower stay bf16, about 7.5 GB in all; estimated from the model's layer sizes, not measured) and keep nearly all quality (relative weight error 2.2% on Gaussian
weights; int8 per row 0.9%, NF4 9.2%). Without a kernel the 6-bit weight is rebuilt by a chain of torch operations on every call, which is too slow
and uses a lot of scratch memory. A fused Triton kernel, like the NF4 one that exists, fixes that.

What is built (this repo, tested on CPU, 39 checks in `tests/check_sixbit.py`):

| File | What it holds |
|---|---|
| `families/general/quantize/sixbit_backends.py` | The format (the module docstring is the specification), `SixbitCodec` (torch reference), `TorchSixbitBackend`, `XpuKernelsSixbitBackend` (calls your kernels), `make_sixbit_backend` |
| `families/general/quantize/sixbit.py` | `SixbitLinear`, `SixbitQuantizer`, `quantize_frozen` |
| `tests/fixtures/sixbit_vector.json` | The golden vector: weights, the exact bytes the format gives them, the exact dequantized values. **A kernel must reproduce it bit for bit.** |
| `tests/check_sixbit.py` | The CPU checks, including how the backend calls your kernels (the contract in section 2 is tested there with a fake module) |

Your work has three parts, **in this order**, each needing the owner's "go" before the next:

* **Part A**: the dequantize kernel in the kernels repo (`github.com/okolenmi/oko-xpu-kernels`, Python package `xpu_kernels`).
* **Part B**: a card check in this repo that proves the kernel and the backend agree, and measures it.
* **Part C** (optional, only if the owner says so): a fused linear for few rows.

## 1. Rules (apply to every step; breaking one means stop and report)

1. Read `AGENTS.md` and `docs/developing.md` in this repo before touching anything. The kernels repo's own rules, if it has any, come first there.
2. **One step at a time.** Do step N, run its checks, write its report (section 6), stop and wait for the owner. Never start the next step on your own.
3. **Touch only the files a step lists.** Any other file you think needs a change: stop and ask. Never edit `int8*.py`, `nf4*.py`, `backends.py`,
   `frozen.py`, `sixbit_backends.py`, `sixbit.py` or `tests/fixtures/sixbit_vector.json` (they are fixed; if they look wrong, say so and stop).
4. **Never change a test, tolerance or fixture to make a check pass.** A check that fails means the code is wrong, or you misread the contract; say which.
5. **Never invent an API.** Before you call a function from Triton, torch or `xpu_kernels`, open its source or the nearest working use in the repo
   and read the signature. Use only constructs that the existing NF4 kernel already uses (how it launches, how it picks block sizes, how it gets the
   device stream, how it declares constexpr arguments). A new construct needs the owner's approval.
6. **Never state a number you did not measure in this session.** Timings, bandwidth, error: paste the command and its output. "Should be", "about",
   "probably" are not results; write "not measured".
7. **No installs, no publishing, no version bumps, no pushes** without the owner's explicit word. Do not run `pip install` or `twine`. Do not use
   `git push --force` ever. Commit locally, one commit per step, message = what changed and why in two lines.
8. **No new dependencies.** Standard library, torch, triton (already used), nothing else.
9. **Code style:** short honest names; a comment only for a non-obvious *why* (never history, never measurements, never "TODO"); no debug prints left;
   no function over 40 lines; no copy-pasted blocks (if you copy the NF4 kernel's structure, you are allowed to; if you copy it twice, make a helper).
10. **Stop conditions.** Stop and ask when: a command you were told to run fails twice for a reason you do not understand; the kernels repo does not look
    like section 3 says; a result is bit-wrong by even one value; you want to change something not listed; you are about to spend more than about
    ten tool calls on one problem. Writing a long theory instead of stopping is a failure. Keep tool output short (`| tail -30`), do not paste whole files.

## 2. The contract (what the kernels must offer)

Module `xpu_kernels.triton.sixbit` (a sibling of `xpu_kernels.triton.nf4`; use the same registration the NF4 module uses so that
`importlib.import_module("xpu_kernels.triton.sixbit")` works after install):

```python
def usable(q_lo) -> bool
    # True only for an XPU tensor the kernel can read (right device, uint8, contiguous). Never raises.

def dequant_sixbit(q_lo, q_hi, scale, group, dtype):  # -> Tensor [N, K], dtype in {bfloat16, float16, float32}
    # q_lo uint8 [N, K/2], q_hi uint8 [N, K/4], scale float16 [N, K/group], group in {32, 64, 128}, all contiguous, all on one XPU.
    # Result equals the reference below BIT FOR BIT.

def linear_sixbit(x, q_lo, q_hi, scale, bias, group):  # Part C only
    # x bfloat16/float16 [..., K] with at most 16 rows over all leading dimensions; bias same dtype or None; returns [..., N].
```

The reference (torch, exact; the kernels repo's tests must carry a copy of it, because that repo must not import this one):

```python
def reference_dequant(q_lo, q_hi, scale, group, dtype):
    n, k = q_lo.shape[0], q_lo.shape[1] * 2
    low = torch.stack([q_lo & 15, q_lo >> 4], dim=2).reshape(n, k)
    high = torch.stack([(q_hi >> s) & 3 for s in (0, 2, 4, 6)], dim=2).reshape(n, k)
    codes = (low | (high << 4)).float() - 32
    return (codes * scale.float().repeat_interleave(group, dim=1)).to(dtype)
```

The arithmetic a kernel must follow, exactly: for column `k` of row `n`: low four bits = nibble `k % 2` of byte `k // 2` of `q_lo` (even column in the
low nibble); high two bits = bits `2*(k % 4) .. 2*(k % 4)+1` of byte `k // 4` of `q_hi`; `code = low | (high << 4)` (0..63); value = `float32(code - 32) * float32(scale[n, k // group])`,
one fp32 multiplication, then **one** cast to the output dtype. Do not compute in the output dtype, do not fuse the subtraction into a different
order, do not use division.

## 3. Part A: the dequantize kernel (kernels repo)

**A0. Survey, no edits.** Find the NF4 kernel in the kernels repo. Answer in your report, with file paths and line numbers: where `dequant_nf4` and
`usable` are defined; how the kernel is launched (grid, block size, number of warps); how the output tensor is allocated; where it is registered or
exported; where its tests live and how they are run; whether it has a first-use self-check or an environment switch; how the package version is
set and what the repo's release steps are (describe only, do not run); how the package is installed in the trainer's Python environment (ask the
owner if you cannot tell). Stop.

**A1. Tests first.** In the kernels repo, in the place the NF4 tests live, create the 6-bit tests, following the NF4 tests' structure:
1. Copy `tests/fixtures/sixbit_vector.json` of this repo next to them (copy, do not edit).
2. `reference_dequant` from section 2.
3. Tests: (a) the golden vector: for the vector's `q_lo`, `q_hi`, `scale_bits` (view as fp16) the kernel output in float32 equals `dequant_float32` and in
   bfloat16 equals `dequant_bfloat16`, **exactly** (`torch.equal`), on the XPU; (b) random shapes, every `group` in (32, 64, 128), dtypes
   bfloat16 / float16 / float32, kernel output `torch.equal` to `reference_dequant`: shapes `(16, 128)`, `(64, 4096)`, `(1024, 4096)`, `(4096, 4096)`,
   `(14336, 4096)`, `(4096, 14336)`, `(1152, 1152)`, `(128256, 4096)` (the largest weight of the target model), and `(524304, 4096)` for group 32 and
   bfloat16 only (more than 2^31 elements, the size where a 32-bit offset wraps; its output is 4.3 GB, so skip it with a printed note if the
   card cannot hold it); random codes cover the whole 0..63 range and scales include 0 and subnormal fp16 values;
   (c) `usable` is False for a CPU tensor, for a non-contiguous tensor and for a tensor of the wrong dtype; it never raises;
   (d) the kernel does not allocate except for its output and does not synchronize with the host (mirror whatever the NF4 test says about graph capture).
Run them: they must **fail** because the kernel does not exist. Show the failure in the report. Stop.

**A2. The kernel.** Add `xpu_kernels/triton/sixbit.py` (or the path that mirrors NF4's). Version 1 is the simple one, and it ships first:
* One program per (row, block of columns). The block width is a multiple of `group` and of 4. For each column `k` in the block, compute the byte
  index and the shift with integer arithmetic exactly as in section 2 and load with a gather (the same byte is loaded for neighbouring columns;
  that is fine for version 1). Mask the last block.
* Convert the loaded `uint8` values to `int32` **before** shifting or combining. Convert the code to float32, subtract 32, multiply by the
  float32 scale, cast once to the output dtype, store.
* **Offsets for the output and for `q_lo` must be 64-bit.** A weight with more than 2^31 elements exists (the test `(524304, 4096)`), and a 32-bit
  offset silently wraps there and gives wrong values only in the last rows. That test exists to catch this.
* The output dtype is a `tl.constexpr`; the group size is a `tl.constexpr`.
* `usable(q_lo)` and `dequant_sixbit(...)` as in section 2. Contiguity is checked in `usable`, not fixed by copying inside the kernel entry.
* No other allocation than the output, no `.item()`, no `.cpu()`, no host synchronization (the kernel must be safe inside a captured graph).
Run the A1 tests: all must pass. If any fails, **do not tune; find the bug** (print the first mismatching row and column and compute by hand which
byte and shift it should have read). Stop.

**A3. Timing.** In the kernels repo's benchmark place (where the NF4 timing lives), time for `(4096, 14336)`, group 32, bfloat16 output: the 6-bit
kernel, the torch chain (`reference_dequant`), and the NF4 kernel on the same number of parameters. Use warm-up, then the median of at least 50
runs, with a device synchronization around the timed region. Report milliseconds per 100 million parameters for each. Target: within about 1.5x of
the NF4 kernel per parameter. If you are slower than 2x, do **one** optimization pass (load each byte once and expand it into the columns it covers
instead of gathering), re-run the exactness tests, re-measure, and report both versions. Never accept a faster version that is not bit-exact.
Stop.

**A4. Hand over.** Show the owner `git status` and `git diff --stat` of the kernels repo, the full list of files you added or changed, and what the
release steps would be. Do not bump the version, do not build, do not publish. Wait for the owner; they decide how the trainer environment gets the
kernel (installed from the working tree, or released first). Stop.

## 4. Part B: card check in this repo (after the owner has installed the kernel)

**B1. The part.** Add a part `sixbit` to `tests/check_card.py`: a function `sixbit_kernels()` registered in `PARTS` under the name `"sixbit"`, **not** in
`DEFAULT` (the owner names it, like `graph` and `numerics`). Keep to the file's style (`DEVICE`, `check`, no pytest). It checks, on the card:
1. `make_sixbit_backend("xpu_kernels", DEVICE)` builds (a failure here prints the backend's own `problem()` text; do not catch it).
2. For `nn.Linear(4096, 1024)`, `nn.Linear(4096, 14336)`, `nn.Linear(14336, 4096)` with seeded random weights: quantize with the torch backend on the card
   and dequantize with the torch backend and with the kernel backend; `torch.equal` for bfloat16 and float32.
3. `SixbitLinear` with the kernel backend against `SixbitLinear` with the torch backend, 64 activation rows, bfloat16: outputs `torch.equal`
   (they are the same weight and the same matmul; any difference means the kernel is not exact).
4. A weight with 128256 rows, 4096 columns (the language-model head of the target model) converted from a random bfloat16 tensor, dequantized, and
   its last 16 rows compared `torch.equal` with the torch chain on the same rows.
5. It prints, as `note` lines and not as checks, the time of one dequantization of `(14336, 4096)` for both backends (median of 20, synchronized).
Run: `python -m tests.check_card sixbit`. Also run `python run_tests.py imports trainer` and show that the totals did not get worse. Stop.

**B2. Report numbers.** Run `python -m tests.check_card sixbit` three times and give the three printed timings. Do not write into `docs/`; the owner decides what
goes into `docs/experiment-results.md`.

## 5. Part C (only on the owner's explicit go): fused linear for few rows

Why: while a model *generates* text it multiplies one token (or a handful) per step against each weight. The dequantize path writes the whole dense
weight to memory for every such multiplication; a kernel that reads the 6-bit weight directly moves about a quarter of that data.

**C1. Tests first**, same style as A1, in the kernels repo: for `(N, K)` in `(4096, 4096)`, `(1024, 4096)`, `(14336, 4096)`, `(4096, 14336)`, rows `M` in
1, 2, 3, 4, 8, 16, group 32, dtypes bfloat16 and float16, with and without bias: the result of `linear_sixbit(x, ...)` against
`torch.nn.functional.linear(x.float(), reference_dequant(..., float32), bias.float())`: relative L2 error at most `1e-2`, and no more than 1.5 times
the error of `torch.nn.functional.linear(x, reference_dequant(..., x.dtype), bias)` against the same float32 target. Also a 3-D input `[2, 8, K]`
(16 rows) returns shape `[2, 8, N]`. They must fail first. Stop.

**C2. The kernel.** Accumulate in float32. One program per block of output columns; each reads the 6-bit weight rows it needs once and
multiplies against all `M` activation rows. Same 64-bit offset and no-host-sync rules as in A2. Run C1: all must pass. Stop.

**C3. Timing.** For the four shapes and `M` in 1, 4, 16: the fused kernel against `F.linear(x, dequant_sixbit(...))` (the path used for more rows). Report
milliseconds and effective gigabytes per second of weight data read (`N * K * 0.8125 / time`). Also report the card's memory bandwidth as printed by
the vendor tool or `torch.xpu.get_device_properties(0)` **if that shows it; otherwise write "not measured"**. Target: faster than the dequantize path
at every listed size; if not, say so. Stop.

**C4. Hand over**, as in A4.

## 6. Report template (after every step; keep it under 40 lines)

```
STEP: <id>
DID: <files added/changed, one line each>
RAN: <each command> -> <last lines of its output, verbatim>
RESULT: <what passed, what failed; numbers only if printed above>
NOT CHECKED: <everything you did not run or could not measure>
QUESTIONS: <anything you were unsure of; "none" only if true>
```

## 7. The mistakes this task is most likely to meet

* Passing the check on a tiny shape and never running the big ones. The big shapes are the point; a kernel that is right for `(64, 4096)` and
  wrong for `(128256, 4096)` is wrong.
* Doing the multiplication in bfloat16 "to save a cast". The reference multiplies in float32 and casts once; anything else is off by one bit in some places.
* Treating the high-bit plane like the low one. `q_lo` holds **two** codes per byte (nibbles), `q_hi` holds **four** (two bits each). The shifts are 4*(k%2) and 2*(k%4).
* Signed instead of unsigned shifts: load `uint8`, widen to `int32`, then shift.
* Believing a speed-up that came from not synchronizing the device before reading the clock.
* "Fixing" a failing exactness test by comparing with `allclose`. The contract is `torch.equal`.
* Adding a fallback path inside the kernel module. Fallbacks live in `XpuKernelsSixbitBackend` (this repo); the kernel module either runs or `usable` says no.

## 8. Closing

When the owner has accepted A (and B, and C if it was asked for): this file moves to `archive/` (name it `sixbit-kernels-done.md`), `docs/status.md` gets a
row saying what was verified on the card with the numbers the owner chose to keep, `docs/internals/kernels.md` gets the kernel's entry beside NF4's,
and the timings go to `docs/experiment-results.md`. The owner or Claude does that, not the local model, unless asked.
