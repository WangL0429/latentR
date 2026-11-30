from pathlib import Path
from datetime import timedelta
import torch, copy, os, time, json, hashlib
from torch import distributed as dist
from .paths import RL as ROOT, SFT
from .utils import read, save, file_hash, signature
from .data import Dataset
from .policy import prepare
from .model import build
from .rollouts import Question, collect, learn_batch, mu

RESULT = ROOT / "results"
ARMS = ("R0", "R3")


def labels(tokenizer, chars):
    ids = [tokenizer.encode(c, add_special_tokens=False) for c in chars]
    assert all(len(x) == 1 for x in ids)
    return [x[0] for x in ids]


def gather(items, world, rank):
    if world == 1:
        return items
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(items, gathered, dst=0)
    return [v for part in gathered for v in part] if rank == 0 else []


def sync(world):
    if world > 1:
        dist.barrier()


def store(path, state):
    temp = path.with_suffix(".partial")
    torch.save(state, temp)
    temp.replace(path)


@torch.no_grad()
def gate(q, head):
    coeff = torch.zeros((1, 256, 16), device=q.z0.device)
    for _ in range(4):
        coeff += mu(head, q.hidden(q.state(coeff)))
    actual = q.state(coeff)[0]
    ref, _ = q.obj.run_states(q.c)
    assert torch.equal(actual, ref), float((actual - ref).abs().max())
    hs = q.obj.answer(ref, q.c["answer"])
    lg = q.model.lm_head(hs[-1:])[0].float()[q.ids]
    phi, pred = q.score(actual[None])
    assert torch.allclose(phi[0], lg.log_softmax(-1)[q.gold], atol=1e-4) and int(
        pred[0]
    ) == int(int(lg.argmax()) == q.gold)
    return {
        "parity_z4_max_abs": float((actual - ref).abs().max()),
        "valid_option_logp": float(phi[0]),
    }


def train(mode):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    if world > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=45))
    summary = read(RESULT / "pool_summary.json")
    pool = read(ROOT / "pool.json")
    assert (
        len(pool) == summary["selected"] == 55076
        and file_hash(ROOT / "pool.json") == summary["sha256"]
    )
    n = len(pool)
    model, bank, obj = build(rank)
    warm = SFT / "results/answer_only_s0.pt"
    warmsha = file_hash(warm)
    assert warmsha == read(SFT / "results/epoch1.json")["sha256"]["answer_only"]
    ck = torch.load(warm, map_location="cpu", weights_only=True)
    obj.load_state_dict(ck["state"])
    assert signature(obj.parameters()) == ck["signature"]
    model.eval().requires_grad_(False)
    obj.eval().requires_grad_(False)
    bank.select(0)
    reference = copy.deepcopy(obj.policy).eval().requires_grad_(False)
    heads = {arm: copy.deepcopy(reference).requires_grad_(True) for arm in ARMS}
    opts = {k: torch.optim.Adam(v.parameters(), lr=1e-5) for k, v in heads.items()}
    proc = Dataset(True)
    cursor = 0
    contract = {
        "pool": summary["sha256"],
        "warm": warmsha,
        "design": hashlib.sha256(
            "".join(
                file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            ).encode()
        ).hexdigest(),
    }
    latest = RESULT / "latest.pt"
    if latest.is_file():
        state = torch.load(latest, map_location=device, weights_only=True)
        assert state["contract"] == contract
        cursor = state["next_row"]
        assert 0 <= cursor <= n and cursor % 4 == 0
        for a in ARMS:
            heads[a].load_state_dict(state["heads"][a])
            opts[a].load_state_dict(state["optim"][a])
    if mode == "bootstrap" and cursor >= 4:
        if world > 1:
            dist.destroy_process_group()
        return
    started = time.monotonic()
    logs = []
    end = cursor
    for start in range(cursor, n, 4):
        records = pool[start : start + 4]
        work = {a: [] for a in ARMS}
        qa = []
        for j in range(rank, len(records), world):
            shard, i, choices, gold = records[j]
            row = proc([(shard, i)])
            row["answer"]["targets"] = torch.empty(0, dtype=torch.long)
            assert "teacher" not in row
            c = prepare(model, bank, row, device, "N")
            q = Question(
                model,
                bank,
                obj,
                c,
                labels(proc.proc.tokenizer, choices),
                choices.index(gold),
                int(os.environ.get("RL_CHUNK", "4")),
            )
            met = {}
            if start == 0 and j == 0:
                info = gate(q, reference)
                save(
                    RESULT / "gate.json",
                    dict(
                        **info,
                        shard=shard,
                        row=i,
                        warm=warmsha,
                        eligible=n,
                        trainable_parameters=sum(
                            x.numel() for x in reference.parameters()
                        ),
                    ),
                )
            for a in ARMS:
                item, met[a] = collect(q, heads[a], a, 1000003 * shard + i)
                work[a].append(item)
            qa.append(dict(shard=shard, row=i, arms=met))
            del q, c, row
        stepstats = {
            a: learn_batch(
                heads[a], reference, opts[a], work[a], dist, world, len(records), device
            )
            for a in ARMS
        }
        batchrows = gather(qa, world, rank)
        end = start + len(records)
        if rank == 0:
            logs.append(dict(end=end, rows=batchrows, grad_kl_factor=stepstats))
        checkpoint = end == 4 or end % 128 == 0 or end == n
        if checkpoint:
            signs = {a: signature(heads[a].parameters()) for a in ARMS}
            alls = gather([signs], world, rank)
            if rank == 0:
                assert all(x == signs for x in alls)
                store(
                    latest,
                    dict(
                        contract=contract,
                        next_row=end,
                        heads={a: h.state_dict() for a, h in heads.items()},
                        optim={a: o.state_dict() for a, o in opts.items()},
                    ),
                )
                save(RESULT / f"metrics_{end:06d}.json", logs)
                logs = []
                status = dict(
                    rows_per_arm=end,
                    total=n,
                    updates=end // 4,
                    world=world,
                    head_hashes=signs,
                    seconds_this_invocation=time.monotonic() - started,
                    peak_reserved_MiB=int(torch.cuda.max_memory_reserved() / 2**20),
                )
                save(RESULT / "progress.json", status)
                print(json.dumps(status), flush=True)
                if end == 4:
                    save(
                        RESULT / "first_update.json",
                        dict(
                            **status,
                            metrics=stepstats,
                            warm_policy=signature(reference.parameters()),
                        ),
                    )
            sync(world)
            if mode == "bootstrap":
                break

    if mode != "bootstrap" and end == n:
        for a in ARMS:
            if rank == 0:
                store(
                    RESULT / f"{a}_final.pt",
                    dict(
                        head=heads[a].state_dict(),
                        contract=contract,
                        rows=n,
                        steps=n // 4,
                    ),
                )

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Run the first four questions and save a restart checkpoint.",
    )
    train("bootstrap" if parser.parse_args().bootstrap else "full")
