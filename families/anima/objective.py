"""Anima's training objective: rectified flow with the model's own shift."""

from __future__ import annotations

from diffusion.flow import FlowObjective


class AnimaObjective(FlowObjective):
    SHIFT = 3.0  # the value ComfyUI samples Anima with; training on the same shift keeps the two consistent
