"""6-bit frozen weights: the byte layout (pinned by a golden vector a fused kernel must reproduce), the quantization error, the module and the
conversion pass, and how the kernel backend hands work to its kernels or falls back to the torch chain. CPU only; the kernels themselves are
checked on the card."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from families.general.adapters.layers import AdaptedLinear
from families.general.quantize.frozen import FrozenQuantizer
from families.general.quantize.sixbit import SixbitFormat, quantize_frozen
from families.general.quantize.sixbit_backends import (GROUPS, SMALL_ROWS, SixbitCodec, TorchSixbitBackend, XpuKernelsSixbitBackend,
                                                       make_sixbit_backend)
from families.general.quantize.weight import FrozenLinear
from .support import check, raises, run

VECTOR = Path(__file__).parent / "fixtures" / "sixbit_vector.json"
rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()


def golden_vector():
    """The bytes of the pinned weights: packing order, scale rounding, ties to even, a group of zeros, an outlier that sets its group's scale."""
    v = json.loads(VECTOR.read_text())
    weight = torch.tensor(v["weight"], dtype=torch.float32)
    lo, hi, scale = SixbitCodec.quantize(weight, v["group"])
    check(lo.tolist() == v["q_lo"] and hi.tolist() == v["q_hi"], "the two code planes are the pinned bytes")
    check(scale.dtype == torch.float16 and scale.view(torch.int16).tolist() == v["scale_bits"], "the scales are the pinned fp16 values")
    check(scale[0, 1].item() == 0.0 and SixbitCodec.dequant(lo, hi, scale, 32, torch.float32)[0, 32:].abs().sum() == 0, "a group of zeros has scale 0 and stays zero")
    back = SixbitCodec.dequant(lo, hi, scale, v["group"], torch.float32)
    check(back.tolist() == v["dequant_float32"], "dequantization to float32 is the pinned values")
    check(SixbitCodec.dequant(lo, hi, scale, v["group"], torch.bfloat16).float().tolist() == v["dequant_bfloat16"], "and to bfloat16")
    check(back[0, 0] == weight[0, 0] and back[0, 1] == weight[0, 1], "the largest weights of a group come back exactly")
    check(back[0, 2:8].div(0.0625).tolist() == [0.0, 2.0, 0.0, -2.0, 2.0, -2.0], "halves round to the even code")
    raises(ValueError, lambda: SixbitCodec.quantize(torch.zeros(2, 48), 32), "a width that is not a multiple of the group is refused", "multiple of 32")
    raises(ValueError, lambda: SixbitCodec.quantize(torch.zeros(2, 64), 48), "a group size that no kernel is built for is refused", "48")


def error_and_size():
    """What the format costs: bytes per weight and relative error, which falls as the group shrinks."""
    torch.manual_seed(0)
    weight = torch.randn(256, 1024)
    errors = {}
    for group in GROUPS:
        lo, hi, scale = SixbitCodec.quantize(weight, group)
        errors[group] = rel(SixbitCodec.dequant(lo, hi, scale, group, torch.float32), weight)
        stored = lo.numel() + hi.numel() + scale.numel() * 2
        check(abs(stored / weight.numel() - (0.75 + 2 / group)) < 1e-9, f"group {group} stores {0.75 + 2 / group:.4f} bytes per weight")
    check(errors[32] < errors[64] < errors[128] < 0.04, f"a smaller group is closer to the weight ({errors})")
    check(lo.dtype == torch.uint8 and hi.dtype == torch.uint8 and lo.shape == (256, 512) and hi.shape == (256, 256), "planes are uint8 of K/2 and K/4 columns")


def module_and_pass():
    """The module computes with the rebuilt weight; the pass converts what it can and says why it leaves the rest."""
    torch.manual_seed(1)
    layer = nn.Linear(256, 64)
    backend = TorchSixbitBackend()
    six = FrozenLinear(layer, SixbitFormat(backend, 32))
    x = torch.randn(5, 256)
    dense = SixbitCodec.dequant(six.weight_lo, six.weight_hi, six.weight_scale, 32, torch.float32)
    check(torch.equal(six(x), F.linear(x, dense, layer.bias)), "the forward is the linear of the rebuilt weight, bias included")
    check(rel(six(x), layer(x)) < 0.03, f"and close to the original layer ({rel(six(x), layer(x)):.4f})")
    check({"weight_lo", "weight_hi", "weight_scale", "bias"} <= {k for k, _ in six.named_buffers()}, "the stored tensors are buffers (they move with the layer)")
    check(six.stored_bytes == 64 * 256 * 3 // 4 + 64 * 8 * 2, f"stored_bytes counts the planes and the scales ({six.stored_bytes})")
    bf = six(x.bfloat16())
    check(bf.dtype == torch.bfloat16 and rel(bf, six(x)) < 0.02, "a bfloat16 activation gives a bfloat16 result")

    adapted = AdaptedLinear(nn.Linear(256, 64), kind="lora", rank=4, alpha=4.0)
    net = nn.Sequential(nn.Linear(256, 64), nn.Linear(100, 32), nn.Linear(256, 2), nn.ReLU(), adapted)
    report = FrozenQuantizer(SixbitFormat(backend), min_params=1000).run(net)
    check(isinstance(net[0], FrozenLinear) and report.layers == 1 and report.summary().startswith("6-bit base weights"), "an eligible linear is converted and reported")
    check(not isinstance(net[1], FrozenLinear) and not isinstance(net[2], FrozenLinear), "a width off the group and a layer under min_params stay as they were")
    check(net[4] is adapted and any("adapted layer" in why for why in report.skipped), "an adapted layer is left alone and says why")
    check(any("multiple of 32" in why for why in report.skipped) and any("parameters" in why for why in report.skipped), f"the reasons are named ({report.skipped})")
    check(report.bytes_after < report.bytes_before / 2, f"it saves memory ({report.bytes_before} -> {report.bytes_after})")
    check(FrozenQuantizer(SixbitFormat(backend), 0).weight_error(layer.weight) < 0.03, "weight_error reports the relative error of one weight")
    again = quantize_frozen(net, backend="torch", min_params=1000)
    check(again.layers == 0, "a converted layer is not converted twice")
    raises(ValueError, lambda: SixbitFormat(backend, group=48), "an unsupported group is refused at construction", "48")


def memory_bounds():
    """Quantizing in row slices gives the bytes of the whole weight, and the pass hands the allocator's cache back as it goes."""
    from families.general.quantize import sixbit_backends

    torch.manual_seed(2)
    weight = torch.randn(70, 128) * torch.rand(70, 1)
    whole = SixbitCodec.quantize(weight, 32)
    with mock.patch.object(sixbit_backends, "CHUNK_ELEMENTS", 128 * 3):  # three rows a pass, so 70 rows end on a short slice
        sliced = SixbitCodec.quantize(weight, 32)
    check(all(torch.equal(a, b) for a, b in zip(whole, sliced, strict=True)), "slices of rows give the same planes and scales as the whole weight")
    layer = nn.Linear(64, 64)
    staged = FrozenQuantizer._staged(layer, "cpu")
    check(staged is not layer and torch.equal(staged.weight, layer.weight), "a layer moved to the device is a copy of its own, not the network's layer")
    FrozenQuantizer._free_dense(staged, FrozenLinear(staged, SixbitFormat(TorchSixbitBackend())))
    check(staged.weight.numel() == 0 and layer.weight.numel() == 64 * 64, "after conversion the staged dense weight is emptied and the network's own weight is untouched")
    check(FrozenQuantizer._staged(layer, None) is layer, "without a device nothing is copied")
    calls = []
    net = nn.Sequential(*[nn.Linear(64, 64) for _ in range(20)])
    FrozenQuantizer(SixbitFormat(TorchSixbitBackend()), min_params=0).run(net, release=lambda layers: calls.append(layers))
    check(calls == [8, 16, 20], f"release is called every few layers and once at the end, with the count done ({calls})")


def kernel_backend():
    """The kernel backend uses a kernel that can take the tensor, only for the sizes the kernel is built for, and the torch chain otherwise."""
    torch.manual_seed(2)
    weight, backend = torch.randn(64, 256), TorchSixbitBackend()
    lo, hi, scale = backend.quantize(weight, 32)
    dense = backend.dequant(lo, hi, scale, 32, torch.float32)
    calls = []
    module = SimpleNamespace(usable=lambda q: True,
                             dequant_sixbit=lambda *a: calls.append("dequant") or SixbitCodec.dequant(*a),
                             linear_sixbit=lambda x, lo, hi, sc, bias, g: calls.append("linear") or F.linear(x, SixbitCodec.dequant(lo, hi, sc, g, x.dtype), bias))
    fused = XpuKernelsSixbitBackend()
    fused._module = module
    check(torch.equal(fused.dequant(lo, hi, scale, 32, torch.float32), dense) and calls == ["dequant"], "the kernel dequantizes when it can")
    few, many = torch.randn(SMALL_ROWS, 256).bfloat16(), torch.randn(SMALL_ROWS + 1, 256).bfloat16()
    calls.clear()
    fused.linear(few, lo, hi, scale, None, 32)
    fused.linear(many, lo, hi, scale, None, 32)
    check(calls == ["linear", "dequant"], f"few rows take the fused linear, more rows rebuild the weight and multiply ({calls})")
    calls.clear()
    fused.linear(few.reshape(2, SMALL_ROWS // 2, 256), lo, hi, scale, None, 32)
    check(calls == ["linear"], "rows are counted over every leading dimension")
    fused.linear(few.float(), lo, hi, scale, None, 32)
    check(calls == ["linear", "dequant"], "a float32 activation does not take the fused linear")
    module.usable = lambda q: False
    calls.clear()
    out = fused.dequant(lo, hi, scale, 32, torch.float32)
    fused.linear(few, lo, hi, scale, None, 32)
    check(calls == [] and torch.equal(out, dense), "a tensor the kernel refuses is handled by the torch chain")
    bare = XpuKernelsSixbitBackend()
    bare._module = SimpleNamespace(usable=lambda q: True, dequant_sixbit=lambda *a: calls.append("dequant") or SixbitCodec.dequant(*a))
    calls.clear()
    bare.linear(few, lo, hi, scale, None, 32)
    check(calls == ["dequant"], "a kernel module without a fused linear still serves every size")

    with mock.patch("importlib.import_module", side_effect=ImportError("none")):
        check("not importable" in (XpuKernelsSixbitBackend().problem() or ""), "a missing package is reported with the fix")
        raises(RuntimeError, lambda: make_sixbit_backend("xpu_kernels", "xpu"), "asking for the kernels when they are missing raises", "6-bit backend xpu_kernels")
        check(isinstance(make_sixbit_backend("auto", "xpu"), TorchSixbitBackend), "auto falls back to torch when the package is missing")
    with mock.patch("importlib.import_module", return_value=SimpleNamespace(usable=lambda q: True)):
        check("lacks dequant_sixbit" in (XpuKernelsSixbitBackend().problem() or ""), "a package whose module lacks the kernel is reported")
    check(isinstance(make_sixbit_backend("auto", "cpu"), TorchSixbitBackend), "auto on a CPU uses the torch version")
    raises(ValueError, lambda: make_sixbit_backend("nope", "cpu"), "an unknown 6-bit backend is refused", "nope")


if __name__ == "__main__":
    run(golden_vector, error_and_size, module_and_pass, memory_bounds, kernel_backend)
