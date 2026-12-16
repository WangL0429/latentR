"""Pure CPU contracts shared by preparation, training and post-hoc audits."""
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

SPLITS = {'train': (4434, 3400), 'val': (559, 425), 'test': (577, 426)}
SIZES = {'vp_test': 577, 'vstar': 191, 'hrbench_4k': 800, 'hrbench_8k': 800}
ARMS = ('whole', 'fixed', 'alternating')
CAP = 4194304
SEED = 0
SPLIT_SHA = '481b17db8602633492c262762d9c48d56eaefd93b92e1f64bb563a7b8668ae95'
QA_SHA = 'e6e25232ae5519e9eb040ac0dc2872e560c0e3806835c9d3c3276fe242b52ccc'


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprint(rows):
    ordered = sorted(rows, key=lambda row: row['id'])
    data = ''.join(f"{r['id']}\t{r['sha256']}\t{r['split']}\n" for r in ordered)
    return hashlib.sha256(data.encode()).hexdigest()


def audit(rows):
    ids = {r['id']: [r['sha256'], r['split'], digest([r['question'], r['gold']])] for r in rows}
    if len(ids) != len(rows) or fingerprint(rows) != SPLIT_SHA or digest(ids) != QA_SHA:
        raise ValueError('VisualProbe IDs, images, split or QA contents differ from the verified run')
    seen = set()
    for split, expected in SPLITS.items():
        part = [r['sha256'] for r in rows if r['split'] == split]
        if (len(part), len(set(part))) != expected or seen.intersection(part):
            raise ValueError(f'Wrong size or image leakage in {split}')
        seen.update(part)
    return {'split_sha256': SPLIT_SHA, 'qa_sha256': QA_SHA, 'sizes': SPLITS}


def children(q):
    if q not in range(4):
        raise ValueError('Quadrant must be in [0, 3]')
    start = 8 * (q // 2) + 2 * (q % 2)
    return (start, start + 1, start + 4, start + 5)


def crop_steps(q, child):
    tiles = children(q)
    slot = tiles.index(child)
    return [(2, q), (4, child), (4, tiles[slot ^ 1]), (4, tiles[slot ^ 2])]


def box(size, divisions, index):
    w, h = size
    row, col = divmod(index, divisions)
    return (round(col*w/divisions), round(row*h/divisions),
            round((col+1)*w/divisions), round((row+1)*h/divisions))


def pairs(ok):
    if len(ok) != 4 or not set(ok) <= {0, 1}:
        raise ValueError('Need one binary outcome for each quadrant in row-major order')
    return [(i, j) for i, good in enumerate(ok) if good for j, bad in enumerate(ok) if not bad]


def batches(n, epoch, init=False):
    indices = list(range(n))
    random.Random(SEED + epoch - 1).shuffle(indices)
    if init:
        indices = indices[:n // 4 * 4]  # Historical L0 drops two shuffled examples per epoch.
    size = 16 if init else 32
    return [indices[i:i+size] for i in range(0, len(indices), size)]


def rate(step, total, init=False):
    if not 1 <= step <= total:
        raise ValueError('Update outside schedule')
    warm = max(1, (int if init else math.ceil)(.05 * total))
    if step <= warm:
        return step / warm
    progress = (step - int(init) - warm) / (total - warm)
    return .1 + .45 * (1 + math.cos(math.pi * progress))


# Historical VisualProbe v2 matcher. Keep these conventions for comparisons.
NUMBERS = dict(zip('zero one two three four five six seven eight nine ten eleven twelve thirteen fifteen twenty'.split(),
                   map(str, [*range(14), 15, 20])))


def tokens(text):
    text = re.sub(r'[^\w\s]', ' ', unicodedata.normalize('NFKC', text).lower())
    words = [NUMBERS.get(w, w) for w in text.split()]
    return {w[:-1] if len(w) > 3 and w.endswith('s') else w for w in words}


def match(pred, gold):
    a, b = tokens(pred), tokens(gold)
    return int(bool(a and b) and (a <= b or b <= a))
