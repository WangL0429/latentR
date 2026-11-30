"""Score SFT, R0 and R3 with the same deterministic answer interface."""

from pathlib import Path
from collections import defaultdict
import argparse, json
import numpy as np
import torch
from .data import Dataset
from .model import build
from .paths import SFT, RL, WORK
from .policy import prepare
from .utils import file_hash, save, signature
from .bench_stats import cluster_ci


def summarize(rows, arms, paired):
    units = defaultdict(list)
    for row in rows:
        units[row["pair_id"] if paired else row["id"]].append(row)
    if any(
        key is None or len(group) != (2 if paired else 1)
        for key, group in units.items()
    ):
        raise ValueError(
            "Expected complete pairs for MMVP and unique ids for other benchmarks"
        )
    scores = (
        np.array(
            [
                [all(r["pred"][arm] == r["gold"] for r in group) for arm in arms]
                for group in units.values()
            ]
        )
        * 100.0
    )
    groups = [str(key) if paired else group[0]["group"] for key, group in units.items()]
    pairs = [(i, j) for i in range(len(arms)) for j in range(i)]
    result = {
        "units": len(units),
        "questions": len(rows),
        "acc_pct": dict(zip(arms, scores.mean(0).tolist())),
    }
    if pairs:
        stats = cluster_ci(
            np.column_stack([scores[:, i] - scores[:, j] for i, j in pairs]),
            groups,
            5000,
            0,
        )
        result["delta_pp"] = {
            f"{arms[i]}_minus_{arms[j]}": {
                "mean": stats["estimate"][k],
                "ci95": stats["ci95"][k],
            }
            for k, (i, j) in enumerate(pairs)
        }
    return result


@torch.inference_mode()
def evaluate(args):
    warm = SFT / "results/answer_only_s0.pt"
    model, bank, obj = build(0)
    ck = torch.load(warm, map_location="cpu", weights_only=True)
    obj.load_state_dict(ck["state"])
    assert signature(obj.parameters()) == ck["signature"]
    model.eval()
    obj.eval()
    heads = {}
    warm_hash = file_hash(warm)
    for arm in args.arms:
        if arm == "SFT":
            heads[arm] = {
                k: v.detach().cpu().clone() for k, v in obj.policy.state_dict().items()
            }
            continue
        state = torch.load(
            RL / "results" / f"{arm}_final.pt", map_location="cpu", weights_only=True
        )
        assert state["contract"]["warm"] == warm_hash
        heads[arm] = state["head"]
    out = args.output or WORK / "eval" / args.interface
    out.mkdir(parents=True, exist_ok=True)
    data = Dataset(False)
    summary = {}
    for name, relative in json.loads(args.manifest.read_text()).items():
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Invalid dataset name")
        path = args.manifest.resolve().parent / relative
        rows = []
        seen = set()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            assert r["id"] not in seen
            seen.add(r["id"])
            r["image"] = str(path.parent / r["image"])
            assert file_hash(Path(r["image"])) == r["image_sha256"]
            letters = "ABCD"[: len(r["options"])]
            assert 2 <= len(r["options"]) <= 4 and r["answer_letter"] in letters
            item = data([r])
            ctx = prepare(model, bank, item, torch.device("cuda:0"), args.interface)
            assert (ctx["original_tokens_in_answer"] > 0) == (args.interface == "B")
            ids = [
                data.proc.tokenizer.encode(c, add_special_tokens=False) for c in letters
            ]
            assert all(len(v) == 1 for v in ids)
            pred = {}
            for arm, head in heads.items():
                obj.policy.load_state_dict(head)
                z, _ = obj.run_states(ctx)
                h = obj.answer(z, ctx["answer"])
                logits = model.lm_head(h[-1:])[0].float()
                pred[arm] = letters[int(logits[[v[0] for v in ids]].argmax())]
            rows.append(
                dict(
                    id=r["id"],
                    group=r.get("group") or r["image_sha256"],
                    pair_id=r.get("pair_id"),
                    gold=r["answer_letter"],
                    pred=pred,
                )
            )
        if not rows:
            raise ValueError(f"Empty benchmark: {name}")
        summary[name] = summarize(rows, list(heads), name.lower() == "mmvp")
        save(out / f"{name}_records.json", rows)
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument(
        "--arms", nargs="+", choices=("SFT", "R0", "R3"), default=["SFT", "R0", "R3"]
    )
    p.add_argument("--interface", choices=("N", "B"), default="B")
    p.add_argument("--output", type=Path)
    evaluate(p.parse_args())
