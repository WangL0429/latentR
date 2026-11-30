import torch

from latentr.rl_math import advantages
from latentr.rollouts import learn_batch, mu
from copy import deepcopy


def test_update():
    torch.manual_seed(42)
    h = torch.randn(4, 4, 3, 3584)
    head = torch.nn.Linear(3584, 16)
    ref = deepcopy(head).requires_grad_(False)
    obs = mu(head, h).detach()
    a = obs + torch.randn_like(obs)
    adv = advantages(torch.tensor([0.0, 0.0, 1.0, 1.0]), None, None, "R0")
    opt = torch.optim.Adam(head.parameters(), lr=1e-5)
    x = learn_batch(head, ref, opt, [(h, a, adv)], None, 1, 1, "cpu")
    assert (
        x[0] > 0
        and x[1] <= 0.05
        and x[2] > 0
        and not torch.equal(head.weight, ref.weight)
    )
    zeros = torch.zeros(8, 4)
    d = zeros.clone()
    d[0, 0] = 1
    phi = zeros.clone()
    phi[0, 0] = 0.4
    terminal = torch.ones(8)
    assert not advantages(terminal, None, None, "R0").any()
    assert torch.equal(
        advantages(terminal, phi, d, "R3")[:, 0],
        advantages(terminal, zeros, d, "R3")[:, 0],
    )
    assert advantages(terminal, phi, d, "R3").abs().sum() > 0
