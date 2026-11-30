from pathlib import Path
from contextlib import nullcontext
from datetime import timedelta
import hashlib, os, time
import numpy as np
import torch
from torch import nn, distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .model import build
from .data import Dataset
from . import zebra as original
from .paths import PACK as PARENT, SFT as ROOT
from .policy import prepare
from .utils import read, save, file_hash

NAMES = ("answer_only",)


def atomic_torch(path, data):
    temp = path.with_suffix(".partial")
    torch.save(data, temp)
    temp.replace(path)


def signature(module):
    h = hashlib.sha256()
    for p in module.parameters():
        h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def optimizer(arm):
    return torch.optim.AdamW(
        [
            {"params": arm.answer_params, "lr": 1e-4},
            {"params": arm.policy.parameters(), "lr": 1e-3},
        ],
        weight_decay=0.05,
    )


def inputs(rows, training):
    return DataLoader(
        rows,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=Dataset(training),
        pin_memory=True,
        prefetch_factor=1,
        multiprocessing_context="fork",
    )


def training(rank, model, bank, arms):
    device = torch.device("cuda", rank)
    manifest = read(PARENT / "results/data_manifest.json")
    ids, sizes, groups = original.schedule(manifest)
    order = hashlib.sha256(
        np.asarray([i for g in groups for i in g], dtype=np.int64).tobytes()
    ).hexdigest()
    assert (
        order == "0130487712791cfd332e09a388dbe99612c8641196baabedeff8422673c77bbe"
        and len(groups) == 5700
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.model.language_model.train()
    nets = [
        DDP(
            a,
            device_ids=[rank],
            output_device=rank,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        for a in arms
    ]
    opts = [optimizer(a) for a in arms]
    ck = ROOT / "checkpoints/paired.pt"
    step0 = 0
    n0 = 0
    last_seconds = 0.0
    previous = torch.zeros(1, 3, dtype=torch.float64, device=device)
    if ck.is_file():
        s = torch.load(ck, map_location="cpu", weights_only=True)
        assert s["order"] == order and s["run_sha"] == file_hash(Path(__file__))
        for a, op, arm, optim in zip(arms, opts, s["arms"], s["opts"]):
            a.load_state_dict(arm)
            op.load_state_dict(optim)
        step0 = s["step"]
        n0 = s["rows"]
        last_seconds = s["seconds"]
        previous += s["loss_sums"].to(device)
        del s
    local = [ids[idx] for g in groups[step0:] for idx in g[rank::4]]
    itr = iter(inputs(local, True))
    sumloss = torch.zeros_like(previous)
    seen = 0
    start = time.monotonic()
    for step, g in enumerate(groups[step0:], step0 + 1):
        m = len(g[rank::4])
        assert m * 4 == len(g)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        keys = []
        for j in range(m):
            row = next(itr)
            keys.append(row["key"])
            ctx = prepare(model, bank, row, device, "N")

            for i, net in enumerate(nets):
                with net.no_sync() if j + 1 < m else nullcontext():
                    loss, components = net(ctx)
                    (loss / m).backward()
                    sumloss[i] += components.double()
                    del loss, components
            del ctx, row
            seen += 1
        norms = []
        for arm, opt in zip(arms, opts):
            norms.append(
                float(
                    nn.utils.clip_grad_norm_(
                        arm.parameters(), 1.0, error_if_nonfinite=True
                    )
                )
            )
            opt.step()
        if step == 1 or step % 128 == 0 or step == len(groups):
            sc = sumloss.clone()
            dist.all_reduce(sc)
            sc += previous
            n = seen * 4 + n0
            elapsed = last_seconds + time.monotonic() - start
            if step == 1:
                signatures = [signature(a) for a in arms]
                gate = {
                    "rank": rank,
                    "norms": norms,
                    "keys": keys,
                    "signatures": signatures,
                }
                gates = [None] * 4
                dist.all_gather_object(gates, gate)
                assert len(
                    set(tuple(k) for it in gates for k in it["keys"])
                ) == 32 and all(v > 0 for g_ in gates for v in g_["norms"])
                assert all(
                    len({g_["signatures"][i] for g_ in gates}) == 1
                    for i in range(len(arms))
                )
                if rank == 0:
                    save(
                        ROOT / "results/startup.json",
                        {
                            "step": step,
                            "rows_per_arm": n,
                            "ranks": gates,
                            "order_sha256": order,
                            "total_steps": len(groups),
                            "total_rows_per_arm": len(ids),
                            "trainable_per_arm": sum(
                                p.numel() for p in arms[0].parameters()
                            ),
                            "seconds_to_first_update": elapsed,
                        },
                    )
            if step > 1 and rank == 0:
                atomic_torch(
                    ck,
                    dict(
                        seed=0,
                        arms=[a.state_dict() for a in arms],
                        opts=[op.state_dict() for op in opts],
                        step=step,
                        rows=n,
                        seconds=elapsed,
                        order=order,
                        run_sha=file_hash(Path(__file__)),
                        loss_sums=sc.cpu(),
                    ),
                )
                save(
                    ROOT / "results/restart_status.json",
                    dict(step=step, rows_per_arm=n, seconds=elapsed),
                )
            dist.barrier()
    assert 4 * seen + n0 == len(ids) == 182384
    checks = [None] * 4
    sig = [signature(a) for a in arms]
    dist.all_gather_object(checks, sig)
    assert all(x == sig for x in checks)
    if rank == 0:
        hashes = {}
        for name, arm in zip(NAMES, arms):
            path = ROOT / "results" / f"{name}_s0.pt"
            atomic_torch(
                path,
                {
                    "arm": name,
                    "seed": 0,
                    "state": arm.state_dict(),
                    "order": order,
                    "epoch": 1,
                    "rows": len(ids),
                    "signature": signature(arm),
                },
            )
            hashes[name] = file_hash(path)
        save(
            ROOT / "results/epoch1.json",
            dict(
                steps=len(groups),
                rows_per_arm=len(ids),
                seed=0,
                seconds=last_seconds + time.monotonic() - start,
                sha256=hashes,
            ),
        )
    dist.barrier()
    model.gradient_checkpointing_disable()
    model.eval()
    for a in arms:
        a.eval()


def main():
    for directory in ("checkpoints", "results"):
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(3)
    dist.init_process_group("nccl", timeout=timedelta(minutes=45), device_id=dev)
    try:
        model, bank, network = build(rank)
        arms = [network]
        training(rank, model, bank, arms)

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
