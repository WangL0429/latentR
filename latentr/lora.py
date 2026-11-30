"""Minimal LoRA for the frozen Qwen2.5-VL language model attention projections (no peft dependency).
LoRA is switchable: attach() wraps q/k/v/o Linear layers; enabled=False reproduces the base model exactly."""

import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.enabled = True
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        d = (self.drop(x).float() @ self.A.t()) @ self.B.t()
        return y + (self.scale * d).to(y.dtype)


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def attach(language_model, r=8, alpha=16, dropout=0.0, targets=TARGETS):
    """Replace attention projections with LoRALinear. Returns list of LoRALinear."""
    mods = []
    for layer in language_model.layers:
        for name in targets:
            base = getattr(layer.self_attn, name)
            if isinstance(base, LoRALinear):
                raise RuntimeError("already attached")
            m = LoRALinear(base, r, alpha, dropout).to(base.weight.device)
            setattr(layer.self_attn, name, m)
            mods.append(m)
    return mods


def set_enabled(mods, flag):
    for m in mods:
        m.enabled = bool(flag)


def lora_parameters(mods):
    return [p for m in mods for p in (m.A, m.B)]


def base_fingerprint(language_model):
    """Cheap fingerprint of base weights to prove they never change."""
    s = 0.0
    for layer in language_model.layers[::7]:
        for n in TARGETS:
            m = getattr(layer.self_attn, n)
            b = m.base if isinstance(m, LoRALinear) else m
            s += float(b.weight.float().abs().sum())
    return s
