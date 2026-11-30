"""Project all official Zebra-CoT train rows onto question, problem images, final answer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import sqlite3
import pyarrow.parquet as pq

from .paths import PACK as ROOT

DATA = Path(os.environ.get("ZEBRA_DATA", "Zebra-CoT")).expanduser().resolve()
CACHE = ROOT / "packed"
EXPECTED = 182384


def save(path, data):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    temp.replace(path)


def pack(item):
    idx, path = item
    source = pq.ParquetFile(path)
    shard = CACHE / f"{idx:03d}.db"
    part = shard.with_suffix(".building")
    part.unlink(missing_ok=True)
    with sqlite3.connect(part) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute(
            "create table examples(i integer primary key, q text not null, a text not null, slots text not null)"
        )
        db.execute(
            "create table images(i integer, slot integer, data blob not null, primary key(i,slot)) without rowid"
        )
        fields = sorted(
            (n for n in source.schema_arrow.names if n.startswith("problem_image_")),
            key=lambda n: int(n.rsplit("_", 1)[1]),
        )
        n = 0
        biggest = 0
        for batch in source.iter_batches(
            batch_size=16, columns=["Question", "Final Answer", *fields]
        ):
            for row in batch.to_pylist():
                q, a = row["Question"], row["Final Answer"]
                assert q.strip() and a.strip(), (path, n)
                slots = []
                for col in fields:
                    im = row[col]
                    if not im:
                        continue
                    data = im["bytes"]
                    if data is None:
                        if not im.get("path"):
                            continue
                        data = (path.parent / im["path"]).read_bytes()
                    index = int(col.rsplit("_", 1)[1])
                    slots.append(index)
                    db.execute("insert into images values (?,?,?)", (n, index, data))
                db.execute(
                    "insert into examples values (?,?,?,?)",
                    (n, q, a, json.dumps(slots)),
                )
                biggest = max(biggest, len(slots))
                n += 1
        assert n == source.metadata.num_rows
        db.commit()
    part.replace(shard)
    return dict(
        shard=idx,
        file=str(path.relative_to(DATA)),
        rows=n,
        largest_image_count=biggest,
        bytes=shard.stat().st_size,
    )


def main():
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    (ROOT / "packed").mkdir(exist_ok=True)
    paths = sorted(DATA.glob("*/train-*.parquet"))
    assert len(paths) == 163
    with ThreadPoolExecutor(6) as pool:
        info = list(pool.map(pack, enumerate(paths)))
    assert sum(x["rows"] for x in info) == EXPECTED
    save(
        ROOT / "results/data_manifest.json",
        {
            "official_revision": os.environ.get("ZEBRA_REVISION", "unspecified"),
            "rows": EXPECTED,
            "domains": len({p.parent for p in paths}),
            "shards": info,
            "inputs": "question and problem images",
            "target": "complete final answer",
        },
    )
    print("Packed", len(info), "shards and", EXPECTED, "rows", flush=True)


if __name__ == "__main__":
    main()
