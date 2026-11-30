import json
from collections import OrderedDict
from io import BytesIO
import math
import re
import sqlite3

import numpy as np
from PIL import Image, ImageOps

from .paths import PACK as ROOT

CACHE = ROOT / "packed"
MARK = re.compile(r"(?:<image_start>\s*)?\[problem_image_(\d+)\](?:\s*<image_end>)?")


def dbfile(shard):
    local = CACHE / f"{shard:03d}.db"
    return local if local.is_file() else ROOT / "packed" / local.name


def connect(shard):
    return sqlite3.connect(
        "file:" + str(dbfile(shard)) + "?mode=ro&immutable=1", uri=True
    )


def schedule(manifest):
    ids = []
    sizes = []
    for item in manifest["shards"]:
        n = item["shard"]
        db = connect(n)
        for i, size in db.execute(
            "select i, length(q)+length(a) from examples order by i"
        ):
            ids.append((n, i))
            sizes.append(size)
        db.close()
    assert len(ids) == manifest["rows"] == 182384 and len(set(ids)) == len(ids)
    rng = np.random.default_rng(0)
    bins = np.digitize(sizes, [360, 750, 1600, 3000, 6500])
    groups = []
    remainder = []
    for b in range(7):
        a = np.where(bins == b)[0]
        rng.shuffle(a)
        end = len(a) // 32 * 32
        groups.extend(a[i : i + 32].tolist() for i in range(0, end, 32))
        remainder.extend(a[end:].tolist())
    rng.shuffle(remainder)
    groups.extend(remainder[i : i + 32] for i in range(0, len(remainder), 32))
    rng.shuffle(groups)
    assert sum(map(len, groups)) == len(ids) and all(len(g) % 4 == 0 for g in groups)
    return ids, np.asarray(sizes), groups


def thumbnail(images):
    if not images:
        return Image.new("RGB", (448, 448), "black")
    if len(images) == 1:
        return images[0].resize((448, 448), Image.Resampling.BICUBIC)
    cols = math.ceil(math.sqrt(len(images)))
    nr = math.ceil(len(images) / cols)
    board = Image.new("RGB", (448, 448), "black")
    w, h = 448 // cols, 448 // nr
    for i, img in enumerate(images):
        small = ImageOps.contain(img, (w, h))
        x = (i % cols) * w + (w - small.width) // 2
        y = (i // cols) * h + (h - small.height) // 2
        board.paste(small, (x, y))
    return board


def size_for_prompt(img, budget):
    # Qwen uses 28-pixel multiples per merged visual token.
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    w, h = img.size
    if min(w, h) < 28 or max(w, h) / min(w, h) > 190:
        padw = max(w, 28, math.ceil(h / 190))
        padh = max(h, 28, math.ceil(w / 190))
        bg = Image.new("RGB", (padw, padh), "white")
        bg.paste(img, (0, 0))
        img = bg
        w, h = img.size
    newh, neww = smart_resize(
        h, w, factor=28, min_pixels=min(65536, budget * 784), max_pixels=budget * 784
    )
    return (
        img.resize((neww, newh), Image.Resampling.BICUBIC)
        if (neww, newh) != img.size
        else img
    )


class FullCollate:
    def __init__(self, model):
        self.model = model
        self.processor = None
        self.dbs = OrderedDict()

    def getrow(self, shard, i):
        db = self.dbs.pop(shard, None)
        if db is None:
            db = connect(shard)
        self.dbs[shard] = db
        if len(self.dbs) > 16:
            self.dbs.popitem(last=False)[1].close()
        q, a, slots = db.execute(
            "select q,a,slots from examples where i=?", (i,)
        ).fetchone()
        images = {}
        for k, blob in db.execute(
            "select slot,data from images where i=? order by slot", (i,)
        ):
            with Image.open(BytesIO(blob)) as src:
                images[k] = src.convert("RGB")
        assert list(images) == json.loads(slots)
        return q, a, images
