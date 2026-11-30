from collections import Counter
import hashlib, json, random, sqlite3
from .paths import PACK, RL as ROOT, ASSETS
from .rules import parse_choice


def read(p):
    return json.loads(p.read_text())


def sha(v):
    return hashlib.sha256(v).hexdigest()


def save(p, v):
    temp = p.with_suffix(".partial")
    temp.write_text(json.dumps(v, ensure_ascii=False) + "\n")
    temp.replace(p)


def main():
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    parent = PACK
    manifest = read(parent / "results/data_manifest.json")
    blocked = set((ASSETS / "eval_image_hashes.txt").read_text().splitlines())
    rows = []
    removed = Counter()
    tasks = Counter()
    total = 0
    for shard in manifest["shards"]:
        n = shard["shard"]
        task = shard["file"].split("/")[0].split(" - ")[-1]
        f = parent / "packed" / f"{n:03d}.db"
        with sqlite3.connect(f"file:{f}?mode=ro&immutable=1", uri=True) as db:
            for i, q, a, slots in db.execute(
                "select i,q,a,slots from examples order by i"
            ):
                total += 1
                slots = json.loads(slots)
                if not slots:
                    removed["no image"] += 1
                    continue
                choice = parse_choice(task, q, a)
                if not choice:
                    removed["ambiguous or outside supported labels"] += 1
                    continue
                images = db.execute(
                    "select slot,data from images where i=? order by slot", (i,)
                ).fetchall()
                assert [s for s, _ in images] == slots and all(b for _, b in images)
                if any(sha(b) in blocked for _, b in images):
                    removed["benchmark image overlap"] += 1
                    continue
                rows.append([n, i, *choice])
                tasks[task] += 1
    assert (
        total == manifest["rows"] == 182384
        and len(rows) + sum(removed.values()) == total
    )
    random.Random(0).shuffle(rows)
    save(ROOT / "pool.json", rows)
    meta = dict(
        source_rows=total,
        selected=len(rows),
        tasks=tasks,
        excluded=removed,
        sha256=sha((ROOT / "pool.json").read_bytes()),
        seed=0,
    )
    save(ROOT / "results/pool_summary.json", meta)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
