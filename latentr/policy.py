"""Explicit four-step acquisition and independent, no-bypass answer scoring."""

from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache
from . import lora


class AdapterBank:
    def __init__(self, model, mods):
        self.model = model
        self.arms = [mods, []]
        for m in mods:
            other = lora.LoRALinear(m.base, 8, 16, 0.0).to(m.base.weight.device)
            with torch.no_grad():
                other.A.copy_(m.A)
                other.B.copy_(m.B)
            self.arms[1].append(other)
        self.active = 0

    def select(self, n):
        if n != self.active:
            for i, layer in enumerate(self.model.model.language_model.layers):
                for j, target in enumerate(lora.TARGETS):
                    setattr(layer.self_attn, target, self.arms[n][i * 4 + j])
            self.active = n
        lora.set_enabled(self.arms[n], True)

    @contextmanager
    def acquisition(self):
        lm = self.model.model.language_model
        was = lm.training
        mods = self.arms[self.active]
        lora.set_enabled(mods, False)
        lm.eval()
        try:
            yield lm
        finally:
            lm.train(was)
            lora.set_enabled(mods, True)


@torch.no_grad()
def prepare(model, bank, row, device, interface):
    assert interface in ("B", "N")
    acq = {k: v.to(device, non_blocking=True) for k, v in row["acq"].items()}
    ids, grid = acq["input_ids"], acq["image_grid_thw"]
    image = ids.eq(model.config.image_token_id)
    features = model.model.get_image_features(acq["pixel_values"], grid)
    if isinstance(features, (tuple, list)):
        features = torch.cat(features, 0)
    assert len(features) == int(image.sum()) and int(grid[-1].prod()) // 4 == 256
    z0 = features[-256:].float().clone()
    emb = model.get_input_embeddings()(ids).clone()
    emb[image] = features.to(emb.dtype)
    pos, _ = model.model.get_rope_index(
        input_ids=ids, image_grid_thw=grid, attention_mask=acq["attention_mask"]
    )
    span = image[0].nonzero().flatten()[-256:]
    cut = int(span[0])
    assert torch.equal(span, torch.arange(cut, cut + 256, device=device))
    with bank.acquisition() as lm:
        pref = lm(
            inputs_embeds=emb[:, :cut],
            position_ids=pos[:, :, :cut],
            attention_mask=acq["attention_mask"][:, :cut],
            use_cache=True,
            return_dict=True,
        )
        cache = pref.past_key_values.to_legacy_cache()
    # The prefix cache belongs exclusively to acquisition. Snapshot suffixes never enter the cache below.
    cpu = row["answer"]
    aid = cpu["ids"].to(device)
    labels = cpu["targets"].to(device)
    p = aid.shape[1]
    if labels.numel():
        aid = torch.cat([aid, labels[:-1][None]], 1)
    amask = torch.ones_like(aid)
    ag = cpu["grid"].to(device)
    aspan = aid[0].eq(model.config.image_token_id).nonzero().flatten()
    assert len(aspan) == 256 and len(ag) == 1 and (aspan[-1] < p - 1)
    apos, _ = model.model.get_rope_index(
        input_ids=aid, image_grid_thw=ag, attention_mask=amask
    )
    aemb = model.get_input_embeddings()(aid).clone()
    aemb[0, aspan] = 0
    answer = (aemb, apos, amask, aspan, p - 1)
    if interface == "B":
        # Build a fresh full B answer forward; never pass the acquisition K/V or its hidden states.
        b_ids = ids if not labels.numel() else torch.cat([ids, labels[:-1][None]], 1)
        b_emb = (
            emb.clone()
            if not labels.numel()
            else torch.cat([emb, model.get_input_embeddings()(labels[:-1])[None]], 1)
        )
        b_emb[0, span] = 0
        b_mask = torch.ones_like(b_ids)
        b_pos, _ = model.model.get_rope_index(
            input_ids=b_ids, image_grid_thw=grid, attention_mask=b_mask
        )
        answer = (b_emb, b_pos, b_mask, span, ids.shape[1] - 1)
    return dict(
        original_tokens_in_answer=(int(image.sum()) - 256 if interface == "B" else 0),
        z0=z0,
        cache=cache,
        prefix_len=cut,
        zpos=pos[:, :, cut : cut + 256],
        acq_mask=acq["attention_mask"][:, : cut + 256],
        answer=answer,
        labels=labels,
    )


class FourStep(nn.Module):
    def __init__(self, model, bank, arm, P, width):
        assert width in (16, 3584)
        super().__init__()
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "bank", bank)
        self.arm = arm
        self.register_buffer("basis", P, persistent=False)
        self.answer_params = nn.ParameterList(lora.lora_parameters(bank.arms[arm]))
        self.policy = nn.Linear(3584, width, device=P.device, dtype=torch.float32)
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)

    def step(self, z, context):
        # Rebuild cache metadata for each call, including backward recomputation. Only frozen prefix K/V are reused.
        with self.bank.acquisition() as lm:
            kv = DynamicCache.from_legacy_cache(context["cache"])
            out = lm(
                inputs_embeds=z.to(torch.bfloat16)[None],
                position_ids=context["zpos"],
                attention_mask=context["acq_mask"],
                past_key_values=kv,
                use_cache=True,
                return_dict=True,
            )
            h = out.last_hidden_state[0].float()
        return self.policy(nn.functional.layer_norm(h, (3584,))).tanh()

    def run_states(self, context):
        start = context["z0"]
        z = start
        coords = []
        total = torch.zeros(256, self.policy.out_features, device=z.device)
        scale = 0.1 * start.norm() / math.sqrt(256 * 4 * self.policy.out_features)
        for t in range(4):
            if torch.is_grad_enabled() and t > 0:
                change = checkpoint(
                    lambda state: self.step(state, context), z, use_reentrant=False
                )
            else:
                change = self.step(z, context)
            total = total + change
            coords.append(total / (t + 1))
            write = total * scale
            z = start + (
                write @ self.basis.T if self.policy.out_features == 16 else write
            )
        return z, coords

    def answer(self, z, answer):
        base, pos, mask, span, start = answer
        emb = base.clone()
        emb[0, span] = z.to(emb.dtype)
        out = self.model.model.language_model(
            inputs_embeds=emb,
            position_ids=pos,
            attention_mask=mask,
            past_key_values=None,
            use_cache=False,
            return_dict=True,
        )
        assert out.past_key_values is None
        return out.last_hidden_state[0, start:]

    def forward(self, context):
        self.bank.select(self.arm)
        z, coords = self.run_states(context)
        hidden = self.answer(z, context["answer"])
        labels = context["labels"]
        if not labels.numel():
            return self.model.lm_head(hidden[-1:])[0].float()

        def token_loss(h, y):
            return nn.functional.cross_entropy(
                self.model.lm_head(h).float(), y, reduction="sum"
            )

        assert len(hidden) == len(labels)
        ce = sum(
            checkpoint(token_loss, h, y, use_reentrant=False)
            for h, y in zip(hidden.split(96), labels.split(96))
        ) / len(labels)
        return ce, torch.stack([ce.detach(), ce.new_zeros(()), ce.new_zeros(())])
