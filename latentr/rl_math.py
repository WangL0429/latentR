"""Fixed on-policy Gaussian REINFORCE arithmetic for the R0--R4 pilot.

Each K x rank residual is one joint action. Gaussian normalizing constants are
omitted from joint_logp; sigma is fixed, so they do not affect its policy gradient.
No PPO ratio, reward-group filtering, or final advantage renormalization is used.
"""

from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


class Policy(nn.Module):
    def __init__(self, dim: int, rank: int):
        super().__init__()
        if dim < 1 or rank < 1:
            raise ValueError("positive dim and rank required")
        self.dim, self.rank = int(dim), int(rank)
        self.head = nn.Linear(self.dim, self.rank)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, h: torch.Tensor, sigma):
        if h.shape[-1] != self.dim:
            raise ValueError("observation width differs from policy dimension")
        scale = _sigma(sigma, h)
        return scale * torch.tanh(self.head(F.layer_norm(h.float(), (self.dim,))))


def _sigma(sigma, reference: torch.Tensor) -> torch.Tensor:
    scale = torch.as_tensor(
        sigma, device=reference.device, dtype=reference.dtype
    ).detach()
    if scale.numel() != 1 or not bool(torch.isfinite(scale)) or not bool(scale > 0):
        raise ValueError("fixed sigma must be one finite positive scalar")
    return scale


def norm_signal(x, floor: float = 0.001, scale_floor: float = 0.05) -> torch.Tensor:
    """Center across G (dimension zero), using a population-SD scale floor.

    A column with population SD <= floor returns zero. Other columns divide by
    max(SD, scale_floor); no division by a near-zero observed SD is permitted.
    """
    if (
        floor < 0
        or not math.isfinite(floor)
        or scale_floor <= 0
        or not math.isfinite(scale_floor)
    ):
        raise ValueError("invalid signal floor")
    x = torch.as_tensor(x)
    if not x.is_floating_point():
        x = x.float()
    if x.ndim < 1 or x.shape[0] < 1 or not bool(torch.isfinite(x).all()):
        raise ValueError("finite signal with nonempty G dimension required")
    centered = x - x.mean(dim=0, keepdim=True)
    std = centered.square().mean(dim=0, keepdim=True).sqrt()
    return torch.where(
        std > floor, centered / std.clamp_min(scale_floor), torch.zeros_like(centered)
    )


def advantages(
    rewards, phi, delta, arm: str, signal_floor: float = 0.001
) -> torch.Tensor:
    """R0/R4 terminal; R1 + immediate; R2 + counterfactual; R3 both."""
    if arm not in ("R0", "R1", "R2", "R3", "R4"):
        raise ValueError("unknown arm")
    r = torch.as_tensor(rewards)
    if not r.is_floating_point():
        r = r.float()
    if r.ndim != 1 or r.numel() < 1:
        raise ValueError("rewards must be G")
    arrays = []
    for name, value in [("phi", phi), ("delta", delta)]:
        if value is not None:
            value = torch.as_tensor(value, device=r.device, dtype=r.dtype)
            if value.ndim != 2 or value.shape[0] != r.shape[0] or value.shape[1] < 1:
                raise ValueError(name + " must be G x T")
            arrays.append((name, value))
    t = arrays[0][1].shape[1] if arrays else 4
    if any(value.shape[1] != t for _, value in arrays):
        raise ValueError("phi and delta must share T")
    values = dict(arrays)
    result = norm_signal(r, floor=1e-6, scale_floor=0.05)[:, None].expand(-1, t).clone()
    if arm in ("R1", "R3"):
        if "phi" not in values:
            raise ValueError("this arm requires phi")
        if t > 1:
            result[:, 1:] += 0.1 * norm_signal(
                torch.diff(values["phi"], dim=1), floor=signal_floor, scale_floor=0.05
            )
    if arm in ("R2", "R3"):
        if "delta" not in values:
            raise ValueError("this arm requires delta")
        result += 0.5 * norm_signal(
            values["delta"], floor=signal_floor, scale_floor=0.05
        )
    return result


def joint_logp(actions: torch.Tensor, mu: torch.Tensor, sigma) -> torch.Tensor:
    """Unnormalized joint Gaussian log probability, summed over K and rank."""
    if actions.shape != mu.shape or mu.ndim < 2:
        raise ValueError("actions and mu must have identical [..., K, rank] shape")
    scale = _sigma(sigma, mu)
    return -0.5 * ((actions.detach() - mu) / scale).square().sum(dim=(-1, -2))


def joint_kl(mu: torch.Tensor, old_mu: torch.Tensor, sigma) -> torch.Tensor:
    """KL between equal-fixed-sigma joint Gaussians; old mean is detached."""
    if mu.shape != old_mu.shape or mu.ndim < 2:
        raise ValueError("means must have identical [..., K, rank] shape")
    scale = _sigma(sigma, mu)
    return 0.5 * ((mu - old_mu.detach()) / scale).square().sum(dim=(-1, -2))


def policy_objective(
    policy: Policy,
    obs: torch.Tensor,
    actions: torch.Tensor,
    adv: torch.Tensor,
    sigma,
    beta: float = 0.001,
):
    """One on-policy REINFORCE objective; obs/actions/advantages are stopgrad.

    clone() is deliberate: obs can originate in torch.inference_mode(). A normal
    detached tensor is required to save the input for the live linear head's
    weight gradient. All G,T averaging occurs after joint K,rank summation.
    """
    if obs.ndim != 4 or actions.ndim != 4 or adv.ndim != 2:
        raise ValueError("expected obs[G,T,K,d], actions[G,T,K,rank], adv[G,T]")
    if obs.shape[:3] != actions.shape[:3] or adv.shape != actions.shape[:2]:
        raise ValueError("objective dimensions differ")
    if beta < 0 or not math.isfinite(beta):
        raise ValueError("beta must be finite and nonnegative")
    frozen_obs = obs.detach().clone()
    frozen_actions = actions.detach().clone()
    frozen_adv = adv.detach().clone()
    mu = policy(frozen_obs, sigma)
    logp = joint_logp(frozen_actions, mu, sigma)
    reference_kl = joint_kl(mu, torch.zeros_like(mu), sigma)
    reinforce_loss = -(frozen_adv * logp).mean()
    kl_mean = reference_kl.mean()
    loss = reinforce_loss + beta * kl_mean
    diagnostics = {
        "mu": mu.detach(),
        "joint_logp": logp.detach(),
        "reference_joint_kl": reference_kl.detach(),
        "reinforce_loss": reinforce_loss.detach(),
        "reference_kl_mean": kl_mean.detach(),
        "loss": loss.detach(),
    }
    return loss, diagnostics


def compute_proxy(
    length, hidden: int = 3584, layers: int = 28, params: float = 7e9
) -> float:
    """Declared token/attention forward-FLOP proxy; not elapsed GPU time."""
    length, hidden, layers, params = map(float, (length, hidden, layers, params))
    if not all(math.isfinite(v) for v in (length, hidden, layers, params)):
        raise ValueError("finite proxy inputs required")
    if length < 0 or min(hidden, layers, params) <= 0:
        raise ValueError("nonnegative length and positive model constants required")
    return 2 * params * length + 4 * layers * hidden * length * length


def budget_groups(target_cost, group_cost) -> int:
    target_cost, group_cost = float(target_cost), float(group_cost)
    if (
        not math.isfinite(target_cost)
        or target_cost < 0
        or not math.isfinite(group_cost)
        or group_cost <= 0
    ):
        raise ValueError("nonnegative target and positive group cost required")
    return max(1, math.ceil(target_cost / group_cost))
