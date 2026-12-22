# 72. Quantized frozen weights and the owner's kernels

Status: **int8 frozen base weights built, hardware numbers in; NF4 built (CPU-tested, not run on the card).** Kernels: `xpu-kernels` on PyPI (0.4 or newer for the fused GEGLU, the Triton attention and the rewritten weight dequantizer; 0.3.0 has the int8 path with the older dequantizer; source
`github.com/okolenmi/oko-xpu-kernels`): ConvRot INT8 linear, `dL/dx` backward, fused weight dequantizer, fused NF4 dequantizer, fused
rms+rope and rms+adaLN (Anima, phase 8). Measured on the B580 with the trainer's own UNet by the kernels' `debug/probe_sdxl_trainer_step.py`.

## What the kernels are
- `xpu_kernels.int8`: the activation is rotated (Hadamard blocks of 256 along K) and quantized per row; the weight is stored pre-rotated as
  int8 plus a per-output-row fp32 scale; the GEMM is `torch._int_mm`. `K % 256 == 0` and `N % 16 == 0`; the library is built with oneAPI 2025.3 only.
- Backward `dL/dx`: `dequant_weight` (fused SYCL kernel, 3 bytes per parameter, 63 ms for the 2.17 B quantized parameters of the SDXL UNet,
  3.4x the torch chain) then a bf16 matmul (exact gradient of the int8 network), or `linear_dx_int8` (weight stays int8, `dy` quantized per
  row by a fused Triton kernel; about 1.33x the dense path at M=4096, gradient 1.05-1.35% from the bf16 one against 0.93%).
- `xpu_kernels.triton.nf4.dequant_nf4`: fused, bit-exact against the torch chain, 31x faster (0.66 ms per 100 M parameters), no scratch.
- Gates: each fused kernel verifies itself once per process on first use (it synchronises, so first use must be outside a graph capture);
  one environment switch per kernel. The trainer's three eager warm-up steps per shape cover that before any capture.

## What the trainer does with them (`families/general/quantize/`)
- One seam for every stored format: `weight.py` has `FrozenWeight` (shape rule, `quantize`, `dense`, `linear`, cost per weight) and `FrozenLinear`, the layer
  that computes with it; `frozen.py` has `FrozenQuantizer` (one layer at a time, so the peak is one dense weight) and its report; `kernels.py` has the backend
  base and the one rule for `auto`/`xpu_kernels`/`torch`. int8, NF4 and 6-bit are each a format, a module of kernels and a `quantize_frozen`.
- `int8_backends.py`: one `Int8Backend` interface (`prepare`, `linear`, `dequant`, `dx_int8`); `XpuKernelsBackend` (checks the version, falls back per
  call to the dense weight for shapes it cannot take, with a warning) and `TorchBackend` (exact, slow, the reference the checks run and the
  fallback off an XPU). `make_int8_backend(choice, device)`.
- `int8.py`: `Int8LinearFn` (autograd; frozen weight, so only `dL/dx` comes back) and `Int8Format` (`grad="dense"|"int8"`).
- `AdaptedLinear.keep_frozen(format)`: the base weight buffers become the format's tensors (`base_weight`, `base_scale`, `base_scale2`, `base_offset`);
  `frozen_weight` rebuilds the dense weight (merge and DoRA need it and refuse). Inject Adapter ports: `base_precision`, `int8_backend`, `int8_grad`,
  `int8_min_params`; the family exposes `quantize_frozen`.
- The trainer warns when an int8 base runs without graph replay.

## Measured on the card
| | bf16 base | int8 base |
|---|---|---|
| weights (UNet, 662 eligible linears of 2.57 B parameters) | 4.89 GB | 2.84 GB (the project's own run: 2059 MB saved, 652 layers) |
| peak at 512, batch 1 (kernels' probe) | 5.04 GB | 3.00 GB |
| eager step | 367 ms | 930 ms (about 2.5x: the path launches about twice the kernels, 85.8 k aten calls against 44.3 k) |
| **graph-replayed step** | **190 ms** | **210 ms (+10-12%)** |
| the project's own run, batch 3 at 512 | about 1010 ms | about 1500 ms eager, 1450 ms with graph (before the fused dequantizer and the new input-gradient path; retest) |

- In the kernels' probe the INT8 base costs about a tenth of a graph-replayed step for 2 GB. In this tree's own command line (batch 4, 512, rank 16,
  `buckets.max_shapes=4`; minimum over the steps of one shape) the four cells are: bf16 eager 1134 ms, bf16 replayed 1324 ms; int8 eager 1550 ms,
  int8 replayed 1452 ms; live memory 5546 against 3489 MB. So int8 is +37% eager and +10% replayed, and replay helps int8 only a little.
- **Why replay was slower for bf16:** the capture ran the math attention (the memory-efficient backend does not exist on XPU and falls back to it)
  while the eager step runs the flash attention; on this UNet (512, batch 1) forward+backward is 403 ms with flash and 549-559 ms with math.
  Flash cannot be captured (`sycl_ext_oneapi_work_group_scratch_memory` is not available with the SYCL Graph extension), a runtime limit worth
  reporting upstream. The trainer now captures with the math attention explicitly and times each shape's replay against its eager warm-up steps,
  dropping graphs that are not at least 5% faster. Without `buckets.max_shapes` every step's shape is new, the warm-up never completes and each
  shape costs 4-5 s: the graph is captured and never replayed.
- The next lever is on the device: GEMMs 45% of device time, convolutions 22%, attention 5% (13x that with the math fallback).
- It is a different function from the bf16 base (0.9-1.2% from the unquantized weight): the loss curve has to be taken again with it, and the
  trainer's probe compares the base against itself within the same numerics.
- Device time of one bf16 step at 512 (0.263 s over 12 171 kernels): GEMMs 45%, convolutions 22% (not reachable by ConvRot: a conv's contraction is
  spatial; 335 M of the 2.57 B parameters), attention 5%, elementwise and norms 25%.
- Checkpointing's recompute is a third of the captured step (190 ms with it, 142 ms without; peak 5.04 against 6.19 GB). Under capture the host
  cost is gone, so the placement lever (`checkpoint_by=measured`, measured eagerly: 930 against 1010 ms) is worth a bigger share than it showed.
  **Open: the tuner measures eagerly; it should be measured with graph replay in the loop.**
- Host share of an eager step (profiler, shares only): GEMM dispatch 25%, kernel launches 22%, recompute 11%, norms 7.5%, attention 4%, convs 3.4%;
  25 k of 44 k aten calls are view/empty plumbing and cost 4%.
- Profiling on this card: the XPU profiler works (its registration warning is noise). An out-of-memory inside a profiled step loses the device and
  the process dies in a destructor, so it looks like a profiler crash; the protection is the memory budget, not a profiler setting.

## NF4 (built; plan and arithmetic)
- Storage for 2.17 B parameters: bf16 4.34 GB, int8 2.17 GB, NF4 about 1.26 GB (0.5 + 0.06 absmax + 0.02 double-quantized). NF4 is the next step
  down in memory (about 0.9 GB under int8), not a speed plan: forward is dequant plus bf16 GEMM (no int8 GEMM), and the gradient carries the NF4
  weight error (1-2% against 0.9%). Worth it only where memory is binding and speed is not; the loss baseline must be taken again.
- The old tree's `nf4_weight_store` dequantizes through a torch chain (about 40 bytes and 16 bytes of scratch per parameter, about 200 ms per step,
  and a peak that can exceed the bf16 weight's). The kernel above replaces it: output is the only allocation, safe inside a capture.
- Missing library side: double-quantization of the absmax stays on the trainer's side for now; a packer for the one-time conversion is optional.
- Trainer side: built on the same seam as int8 (`FrozenWeight`);
  layers chosen by the same eligibility rule; the narrow linears and 3x3 convs stay bf16. A hybrid (store NF4, re-quantize to int8 per step) is not
  worth it.

## 6-bit (built; verified on the card)
- Why: an 8 B captioning model does not fit 12 GB in bf16, int8 leaves too little for the generation cache, and NF4's weight error is four times that of 6-bit.
- Format: groups of 32 weights along a row share one fp16 scale (absmax / 31); each weight is a signed 6-bit code, stored as two planes (low nibbles, high
  two bits) so that every load is aligned. 0.8125 byte per weight at group 32 (0.78 at 64, 0.77 at 128). The specification is the docstring of
  `families/general/quantize/sixbit_backends.py`; `tests/fixtures/sixbit_vector.json` pins the bytes.
- Relative weight error on random Gaussian weights (CPU, one seed): 6-bit group 32 0.022, per-row int8 0.009, NF4 0.092. Real model weights were not measured.
- The layer is inference only: no adapters, no merge. `TorchSixbitBackend.linear` rebuilds the dense weight per call; the kernel backend routes at most 16
  rows to `linear_sixbit` when the package is usable, and the dequantize kernel serves the rest.
- The kernels are written (`xpu_kernels.triton.sixbit`, see "6-bit as built" below): `dequant_sixbit` is bit-exact against the torch chain, and
  `linear_sixbit` takes at most 16 rows and picks the faster path by row count. The torch chain stays as the backend's fallback when `usable` says no.

## Takeaways that apply regardless
- Gate and escape hatch per kernel (verify once per process, env switch) for any compiled op the trainer adopts.
- `use_deterministic_algorithms(True)` switches on `fill_uninitialized_memory` (2174 fill kernels, 92 ms per forward on their model); `runtime.deterministic`
  clears it.
- Anima: port rope and adaLN with their autograd wrappers (both are differentiable in the library now), with the same gate; re-derive the
  constants (they are tuned for a 3072-wide, 24-head, 128-dim DiT).
- `sycl::tanh` has a data-dependent slow path on this card (3.5x on saturated inputs); any tanh-based activation on saturating inputs is a candidate.

### NF4 as built
`families/general/quantize/`: `nf4_backends.py` (codebook identical to bitsandbytes' to 1e-7, `Nf4Codec` quantize and the torch dequantize chain, `TorchNf4Backend`,
`XpuKernelsNf4Backend` using `xpu_kernels.triton.nf4.dequant_nf4` whenever its gate says the tensor is usable and the torch chain otherwise), `nf4.py`
(`Nf4LinearFn`: forward and backward rebuild the weight and drop it, only the quantized tensors are saved; `Nf4Format`). An adapted layer keeps the packed weight
in `base_weight`, the absmax in `base_scale` and, with double quantization, the second-level scales in `base_scale2` and the mean in `base_offset`, so all of it
moves with the module.
Double quantization is off by default: it saves about 0.05 byte per weight (about 100 MB on the UNet) and costs two kernels per layer call in a launch-bound step.
The trainer's first eager steps verify the fused kernel (it synchronises, so never inside a capture), as for int8. Open: a measured loss comparison against native and int8
(`python -m accept quant-probe` gives the per-region error first; TESTING 29).

### 6-bit as built
`xpu_kernels.triton.sixbit`: `dequant_sixbit` (one program per row and 1024-column block; the planes are read at their true byte width, so the loads
vectorise; bit-exact against the torch chain) and `linear_sixbit` (at most 16 rows; 1-8 rows fused with a per-row reduction, 9-16 rows dequantize +
`F.linear`, the row count choosing the faster path), with a `sixbit_dequant` gate, a `sixbit_linear` gate and `usable(q_lo)`. A closed gate makes
`usable` false and the backend uses the torch chain; `gates()` prints both verdicts.
Measured on the card (2026-12-07, benchmarks in the kernels repo's `temp/sixbit/`, median of 50 synchronized runs): dequantize 4096x14336, group 32,
bf16, 0.431 ms (0.734 ms per 100M parameters), against 9.007 ms for the torch chain (20.9x) and 0.378 ms for the NF4 kernel on the same parameters
(1.14x the 6-bit time). The fused linear against dequantize + `F.linear`, same conditions: 1.29-4.55x faster at 1 activation row, 1.26-2.49x at 4, and
parity at 16 (there the entry point runs the dequantize path: a matrix-unit fused tile measured 0.90-1.10x on the big layers and 0.36x on 1024x4096,
which is launch bound). The card's memory bandwidth is not exposed by the device properties: the read rates (up to 383 GB/s) are the kernels' own
weight traffic divided by their time, so the bandwidth is **not measured**.
