import torch
from transformers import Qwen2_5_VLForConditionalGeneration
from . import lora
from .paths import CFG, ASSETS
from .policy import AdapterBank, FourStep


def model_and_readout(rank):
    torch.manual_seed(0)
    device = torch.device("cuda", rank)
    model = (
        Qwen2_5_VLForConditionalGeneration.from_pretrained(
            CFG["model"],
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    lm = model.model.language_model
    assert all(x.attention_type == "full_attention" for x in lm.layers)
    torch.manual_seed(0)
    mods = lora.attach(lm, 8, 16, 0.0)
    return model, mods


def build(rank):
    model, mods = model_and_readout(rank)
    bank = AdapterBank(model, mods)
    basis = torch.load(
        ASSETS / "basis.pt", map_location=f"cuda:{rank}", weights_only=True
    )["basis"].float()
    assert (
        basis.shape == (3584, 16)
        and float((basis.T @ basis - torch.eye(16, device=basis.device)).abs().max())
        < 1e-4
    )
    obj = FourStep(model, bank, 0, basis, 16)
    return model, bank, obj
