"""Compare the portable initialization to a fresh LoRA attachment on CPU."""
import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'Requires the VisualProbe training environment')
class SelectorInitialization(unittest.TestCase):
    def test_fresh_quadrant_head(self):
        import torch
        from latentr.lora import LoRALinear, lora_parameters
        from visualprobe.fit import initial_quadrant_head
        from visualprobe.model import head
        from visualprobe.protocol import SEED

        bases = [torch.nn.Linear(3584, out, device='meta') for out in [3584, 512, 512, 3584] * 28]
        torch.manual_seed(SEED)
        mods = [LoRALinear(base) for base in bases]
        expected = head(3, 'cpu')
        model = SimpleNamespace(initial=lora_parameters(mods), device='cpu')
        before = torch.random.get_rng_state()
        actual = initial_quadrant_head(model)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), before))
        for a, b in zip(expected.parameters(), actual.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
