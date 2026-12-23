"""The optimizer a trainer talks to: an update rule, parameter groups, and a place for the state.

Parameters of the same shape, dtype, device and learning-rate multiplier form a *stack*; the rule updates a
whole stack at once and its state lives in stacked tensors (persistent, so nothing is stacked or copied back
per step). ``group_size`` caps how many parameters share a stack: 0 means all of them (fastest), 1 means one
at a time (lowest temporary memory), anything between trades the two.
"""

from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass, field
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from storage.tensors import host_copy

from ..runtime.residents import DeviceResident, PinnedTensors
from .algorithms import Algorithm
from .state import Float32Store, StateStore


@dataclass
class ParamGroup:
    params: Sequence[nn.Parameter]
    lr_mult: float = 1.0
    name: str = ""


@dataclass
class _Stack:
    params: list[nn.Parameter]
    lr_mult: float
    state: object = field(default=None)
    steps: int = 0  # updates this stack has received; bias correction counts these, not the run's steps


def _apply(params: list[Tensor], deltas: list[Tensor], decays: list, foreach: bool) -> None:
    """``param = param * decay - delta`` for every parameter; ``decays`` holds None, a float or a 0-dim tensor each."""
    if foreach:
        by_kind: dict[tuple, list[int]] = {}
        for i, p in enumerate(params):
            by_kind.setdefault((p.device, p.dtype), []).append(i)
        for (_, dtype), idx in by_kind.items():
            targets = [params[i].data for i in idx]
            scaled = [i for i in idx if decays[i] is not None]
            if scaled:
                torch._foreach_mul_([params[i].data for i in scaled],
                                    [torch.as_tensor(decays[i], dtype=torch.float32) for i in scaled])
            torch._foreach_sub_(targets, [deltas[i].to(dtype) for i in idx])
        return
    for p, delta, d in zip(params, deltas, decays):
        if d is not None:
            p.data.mul_(d)
        p.data.sub_(delta.to(p.dtype))


def _total_norm(grads: list[Tensor]) -> Tensor:
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in grads]))


class Optimizer(DeviceResident):
    def __init__(self, algorithm: Algorithm, groups: Sequence[ParamGroup], lr: float, *, group_size: int = 0,
                 store: StateStore | None = None, foreach: bool = True, grad_clip: float | None = None):
        self.algorithm, self.foreach, self.grad_clip = algorithm, foreach, grad_clip
        self.store = store or Float32Store()
        self.stacks: list[_Stack] = []
        self._lr = lr
        self._offloaded = False
        self._home = "cpu"
        self._holds_grads = False
        self._touched: set[int] = set()
        self._grad_hooks: list = []
        for group in groups:
            self._add(group, group_size)
        if not self.stacks:
            raise ValueError("the optimizer has no parameters to train")

    def _add(self, group: ParamGroup, group_size: int) -> None:
        by_kind: dict[tuple, list[nn.Parameter]] = {}
        for p in group.params:
            by_kind.setdefault((tuple(p.shape), p.dtype, p.device), []).append(p)
        for (shape, _dtype, device), params in by_kind.items():
            step = group_size or len(params)
            for start in range(0, len(params), step):
                chunk = params[start:start + step]
                shapes = self.algorithm.state_shapes(shape)
                tensors = {name: torch.zeros((len(chunk), *s), dtype=torch.float32, device=device) for name, s in shapes.items()}
                self.stacks.append(_Stack(chunk, group.lr_mult, self.store.wrap(tensors)))

    @property
    def params(self) -> list[nn.Parameter]:
        return [p for stack in self.stacks for p in stack.params]

    @property
    def lr(self) -> float:
        return self._lr

    def set_lr(self, lr: float) -> None:
        self._lr = lr

    def hold_grads(self) -> PinnedTensors:
        """Allocate every gradient once, now, and zero it in place from then on. Gradients created inside a step
        land between the step's activation blocks and keep those segments from being given back; allocated up front
        they sit with the other long-lived tensors. Parameters the backward did not reach are recorded so ``step``
        still skips them, as it does when gradients are dropped."""
        if not self._holds_grads:
            for p in self.params:
                p.grad = torch.zeros_like(p)
                self._grad_hooks.append(p.register_post_accumulate_grad_hook(lambda q: self._touched.add(id(q))))
            self._holds_grads = True
        return PinnedTensors(lambda: [p.grad for p in self.params])

    def zero_grad(self) -> None:
        for p in self.params:
            if self._holds_grads:
                p.grad = torch.zeros_like(p) if p.grad is None else p.grad.zero_()
            else:
                p.grad = None
        self._touched.clear()

    def discard_grads(self) -> None:
        """Forget whatever gradients a failed pass left behind."""
        self.zero_grad()

    def touched(self) -> frozenset[int]:
        """Which parameters the backward since the last ``zero_grad`` reached."""
        return frozenset(self._touched)

    def touch(self, ids: frozenset[int]) -> None:
        """Record parameters reached by a backward that ran as a replayed device graph, whose hooks do not run."""
        self._touched.update(ids)

    @property
    def holds_grads(self) -> bool:
        return self._holds_grads

    @contextmanager
    def suspended(self):
        """Backward passes inside change no parameter: only ``step`` applies gradients, and the caller drops them."""
        try:
            yield
        finally:
            self.discard_grads()

    def _has_grad(self, p: nn.Parameter) -> bool:
        return p.grad is not None and (not self._holds_grads or id(p) in self._touched)

    def grad_norm(self) -> float:
        """Total norm of the gradients the next ``step`` would apply."""
        grads = [p.grad for p in self.params if self._has_grad(p)]
        return float(_total_norm(grads)) if grads else 0.0

    def _clip(self) -> None:
        grads = [p.grad for p in self.params if self._has_grad(p)]
        if not grads:
            return
        scale = torch.clamp(self.grad_clip / (_total_norm(grads) + 1e-6), max=1.0)
        torch._foreach_mul_(grads, scale.to(grads[0].device))

    def step(self, n: int = 1) -> None:
        if self._offloaded:
            raise RuntimeError("optimizer state is offloaded; reload it before stepping")
        if self.grad_clip:
            self._clip()
        targets: list[Tensor] = []
        deltas: list[Tensor] = []
        decays: list = []
        for stack in self.stacks:
            live = [i for i, p in enumerate(stack.params) if self._has_grad(p)]
            if not live:
                continue
            stack.steps += n
            state = self.store.checkout(stack.state)
            whole = len(live) == len(stack.params)
            part = state if whole else {k: v[live] for k, v in state.items()}
            grad = torch.stack([stack.params[i].grad.detach().float() for i in live])
            members = [stack.params[i] for i in live]
            delta, decay = self._update(stack, grad, part, members, stack.steps)
            if not whole:
                for k, v in part.items():
                    state[k][live] = v
            self.store.commit(stack.state, state)
            targets += members
            deltas += delta
            decays += decay
        _apply(targets, deltas, decays, self.foreach)

    def _update(self, stack: _Stack, grad: Tensor, state: dict[str, Tensor], members: list[nn.Parameter], step: int) -> tuple[list[Tensor], list]:
        """The rule's update of ``members`` of one stack: a delta and a decay (None, a number or a 0-dim tensor) for each."""
        delta, decay = self.algorithm.update(grad, state, self._lr * stack.lr_mult, members, step)
        return list(delta.unbind(0)), list(decay.unbind(0)) if isinstance(decay, Tensor) else [decay] * len(members)

    def counters(self) -> list[int]:
        """Updates each stack has received (what a resumed run puts back)."""
        return [stack.steps for stack in self.stacks]

    def set_counters(self, steps: Sequence[int]) -> None:
        if len(steps) != len(self.stacks):
            raise ValueError(f"the saved step counts are for {len(steps)} stacks, this optimizer has {len(self.stacks)}")
        for stack, count in zip(self.stacks, steps, strict=True):
            stack.steps = int(count)

    def reset_states(self) -> None:
        for stack in self.stacks:
            state = self.store.checkout(stack.state)
            self.algorithm.reset_state(state)
            self.store.commit(stack.state, state)
            stack.steps = 0

    def state_tensors(self) -> dict[str, Tensor]:
        """The update rule's state as plain host tensors named ``<stack>.<name>`` (what a resumed run needs besides the weights)."""
        out: dict[str, Tensor] = {}
        for i, stack in enumerate(self.stacks):
            for name, tensor in self.store.checkout(stack.state).items():
                out[f"s{i}.{name}"] = host_copy(tensor)
        return out

    def load_state_tensors(self, tensors: dict[str, Tensor]) -> None:
        """Put back what ``state_tensors`` returned; a different layout (another model, rank or optimizer) is refused."""
        for i, stack in enumerate(self.stacks):
            state = self.store.checkout(stack.state)
            for name, tensor in state.items():
                saved = tensors.get(f"s{i}.{name}")
                if saved is None or tuple(saved.shape) != tuple(tensor.shape):
                    raise ValueError(f"the saved optimizer state does not fit this optimizer (stack {i}, {name!r}); it was written for another model, rank or update rule")
                tensor.copy_(saved.to(device=tensor.device, dtype=tensor.dtype))
            self.store.commit(stack.state, state)

    def footprint_bytes(self) -> int:
        return 0 if self._offloaded else sum(self.store.footprint_bytes(s.state) for s in self.stacks)

    def offload(self) -> None:
        if not self._offloaded:  # the parameters may be away themselves by the time the state returns
            self._home = str(self.stacks[0].params[0].device) if self.stacks else "cpu"
        for stack in self.stacks:
            stack.state = self.store.to(stack.state, "cpu")
        self._offloaded = True

    def reload(self, device: str | None = None) -> None:
        for stack in self.stacks:
            stack.state = self.store.to(stack.state, device or (self._home if self._offloaded else str(stack.params[0].device)))
        self._offloaded = False

    def release(self) -> None:
        for hook in self._grad_hooks:
            hook.remove()
        self._grad_hooks.clear()
        self.stacks = []
        gc.collect()


class FusedOptimizer(Optimizer):
    """Applies each parameter's update the moment its gradient is ready, so gradients never pile up.

    ``begin_step(sub_steps)`` marks the start of an optimizer step that spans ``sub_steps`` backward passes
    (gradient accumulation): the update happens during the last one only. ``step`` and ``zero_grad`` do nothing.
    The state must be float32, because each update touches one member of a stack.
    """

    def __init__(self, algorithm: Algorithm, groups: Sequence[ParamGroup], lr: float, *, group_size: int = 0,
                 store: StateStore | None = None, foreach: bool = False, grad_clip: float | None = None):
        if grad_clip:
            raise ValueError("gradient clipping needs every gradient at once, which a fused optimizer never has")
        super().__init__(algorithm, groups, lr, group_size=group_size, store=store, foreach=foreach)
        if not self.store.in_place:
            raise ValueError("a fused optimizer needs float32 state")
        self._hooks = []
        self._sub_steps = 1
        self._seen = 0
        self._in_backward = False
        self._counted: set[int] = set()  # stacks whose count this step has already advanced
        self._applied = False
        for stack in self.stacks:
            for member, p in enumerate(stack.params):
                if p.requires_grad:
                    self._hooks.append(p.register_post_accumulate_grad_hook(self._on_ready(stack, member)))

    def _on_ready(self, stack: _Stack, member: int):
        def hook(p: Tensor) -> None:
            if p.grad is None:
                return
            if not self._in_backward:
                self._in_backward, self._seen = True, self._seen + 1
            if self._seen < self._sub_steps:
                return
            grad = p.grad.detach().float().unsqueeze(0)
            p.grad = None
            view = {k: v[member:member + 1] for k, v in stack.state.items()}
            # One logical step may touch a stack through several members; they all count as the same update.
            step = stack.steps + (0 if id(stack) in self._counted else 1)
            self._applied = True
            _apply([p], *self._update(stack, grad, view, [p], step), False)
            if id(stack) not in self._counted:
                stack.steps = step
                self._counted.add(id(stack))
        return hook

    def begin_step(self, sub_steps: int = 1) -> None:
        self._in_backward, self._sub_steps, self._seen = False, sub_steps, 0
        self._counted.clear()
        self._applied = False

    @property
    def applied(self) -> bool:
        """Whether this step has already changed a parameter (so a retry would apply it twice)."""
        return self._applied

    def next_pass(self) -> None:
        """Call between the backward passes of one accumulation window."""
        self._in_backward = False

    def step(self, n: int = 1) -> None:
        pass

    def zero_grad(self) -> None:
        pass

    def hold_grads(self) -> PinnedTensors:
        return PinnedTensors(lambda: ())  # each gradient is applied and dropped as soon as it exists

    def discard_grads(self) -> None:
        for p in self.params:
            p.grad = None

    @contextmanager
    def suspended(self):
        """Backward passes inside change nothing: gradients pile up for the caller to drop (the memory probe)."""
        saved = (self._sub_steps, self._seen, self._in_backward)
        self._sub_steps, self._seen, self._in_backward = 2**62, 0, False
        try:
            yield
        finally:
            self._sub_steps, self._seen, self._in_backward = saved
            self.discard_grads()

    def release(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        super().release()
