"""On-policy rollouts in the SFT policy's normalized 256 x 16 coefficient space."""

import math
import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from .rl_math import advantages, joint_kl, joint_logp

G, T, M = 8, 4, 4


class Question:
    def __init__(self, model, bank, obj, context, token_ids, gold, chunk=4):
        self.model, self.bank, self.obj, self.c = model, bank, obj, context
        self.ids, self.gold, self.chunk = token_ids, gold, chunk
        assert context["original_tokens_in_answer"] == 0
        self.z0 = context["z0"]
        self.sigma = 0.1 * self.z0.norm() / math.sqrt(256 * T * 16)

    def state(self, cumulative):
        return self.z0 + (cumulative * self.sigma) @ self.obj.basis.T

    def hidden(self, z):
        c = self.c
        with self.bank.acquisition() as lm:
            pieces = []
            for batch in z.split(self.chunk):
                n = len(batch)
                kv = tuple(
                    tuple(v.expand(n, -1, -1, -1) for v in layer)
                    for layer in c["cache"]
                )
                output = lm(
                    inputs_embeds=batch.bfloat16(),
                    position_ids=c["zpos"].expand(-1, n, -1),
                    attention_mask=c["acq_mask"].expand(n, -1),
                    past_key_values=DynamicCache.from_legacy_cache(kv),
                    use_cache=True,
                    return_dict=True,
                )
                pieces.append(output.last_hidden_state.detach())
        return torch.cat(pieces)

    def score(self, z):
        emb, pos, mask, span, start = self.c["answer"]
        logits = []
        assert start == emb.shape[1] - 1
        for batch in z.split(self.chunk):
            n = len(batch)
            inputs = emb.expand(n, -1, -1).clone()
            inputs[:, span] = batch.to(emb.dtype)
            out = self.model.model.language_model(
                inputs_embeds=inputs,
                position_ids=pos.expand(-1, n, -1),
                attention_mask=mask.expand(n, -1),
                use_cache=False,
                return_dict=True,
            )
            assert out.past_key_values is None
            logits.append(
                self.model.lm_head(out.last_hidden_state[:, -1]).float()[:, self.ids]
            )
        logits = torch.cat(logits)
        return logits.log_softmax(-1)[:, self.gold], logits.argmax(-1).eq(
            self.gold
        ).float()


def mu(head, h):
    return head(F.layer_norm(h.float(), (3584,))).tanh()


def noise(shape, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(shape, generator=gen, device=device)


@torch.no_grad()
def collect(q, head, arm, seed):
    dev = q.z0.device
    eps = noise((T, G, 256, 16), seed, dev)
    alternate = (
        noise((T, G, M, 256, 16), seed + 1000000007, dev) if arm == "R3" else None
    )
    coeff = torch.zeros_like(eps[0])
    hidden = []
    actions = []
    scores = []
    deltas = []
    for step in range(T):
        h = q.hidden(q.state(coeff))
        mean = mu(head, h)
        act = mean + eps[step]
        hidden.append(h.cpu())
        actions.append(act.cpu())
        if arm == "R3":
            # First branch is the observed action. Every alternative uses the same old policy and prefix.
            branches = torch.cat([act[:, None], mean[:, None] + alternate[step]], dim=1)
            total = (coeff[:, None] + branches).flatten(0, 1)
            for _ in range(step + 1, T):
                total = total + mu(head, q.hidden(q.state(total)))
            endpoints = q.score(q.state(total))[0].reshape(G, M + 1)
            deltas.append(endpoints[:, 0] - endpoints[:, 1:].mean(1))
        coeff = coeff + act
        if arm == "R3" or step == T - 1:
            phi, reward = q.score(q.state(coeff))
            scores.append(phi)
    phi = torch.stack(scores, 1) if arm == "R3" else None
    delta = torch.stack(deltas, 1) if arm == "R3" else None
    adv = advantages(reward, phi, delta, arm)
    assert adv.shape == (G, T) and torch.isfinite(adv).all()
    return (torch.stack(hidden, 1), torch.stack(actions, 1), adv.cpu()), {
        "reward_mean": float(reward.mean()),
        "adv_rms": float(adv.square().mean().sqrt()),
        "delta_abs": float(delta.abs().mean()) if delta is not None else 0.0,
    }


def learn_batch(head, reference, opt, data, dist, world, total, device):
    import copy

    opt.zero_grad(set_to_none=True)
    orig = [p.detach().clone() for p in head.parameters()]
    old = []
    for h, a, adv in data:
        h, a, adv = h.to(device), a.to(device), adv.to(device)
        current = mu(head, h)
        with torch.no_grad():
            ref = mu(reference, h)
            old.append(current.detach().clone())
        loss = (
            -(joint_logp(a, current, 1.0) * adv).mean()
            + 0.001 * joint_kl(current, ref, 1.0).mean()
        )
        (loss / total).backward()
    for p in head.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if world > 1:
            dist.all_reduce(p.grad)
    norm = torch.nn.utils.clip_grad_norm_(
        head.parameters(), 0.1, error_if_nonfinite=True
    )
    if float(norm) == 0:
        return 0.0, 0.0, 0.0
    saved = copy.deepcopy(opt.state_dict())
    opt.step()
    trial = [p.detach().clone() for p in head.parameters()]
    with torch.no_grad():
        for k in range(9):
            factor = 2 ** (-k)
            for p, x, y in zip(head.parameters(), orig, trial):
                p.copy_(x + (y - x) * factor)
            drift = torch.zeros((), device=device)
            for (h, _, _), prev in zip(data, old):
                drift += joint_kl(mu(head, h.to(device)), prev, 1.0).mean() / total
            if world > 1:
                dist.all_reduce(drift)
            if float(drift) <= 0.05:
                return float(norm), float(drift), factor
        for p, x in zip(head.parameters(), orig):
            p.copy_(x)
        opt.load_state_dict(saved)
        return float(norm), float(drift), 0.0
