"""Prepare the verified VisualProbe split and local multiple-choice benchmarks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random

from PIL import Image
from .protocol import SEED, SIZES, audit, read, sha, write

BLOCKLIST = Path(__file__).resolve().parents[1] / 'assets/eval_image_hashes.txt'
SOURCE_SHA = '9445e393cffa7adadf56015cb31b27f09e5882eb3157d3a713566cb83bbcf6e0'


def prepare_vp(root, banned, workers):
    source = root / 'train.json'
    if sha(source) != SOURCE_SHA:
        raise ValueError('Use the reference revision of Mini-o3/VisualProbe_train')
    raw = read(source)

    def inspect(item):
        name, = item['images']
        path = (root / Path(name).relative_to('VisualProbe_train')).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Image outside VisualProbe root')
        with Image.open(path) as image:
            w, h = image.size
        return dict(id=item['doc_id'], image=str(path), sha256=sha(path), width=w, height=h,
                    question=item['problem'].removeprefix('<image>').strip(), gold=item['solution'].strip())

    rows, seen = [], set()
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(inspect, raw):
            key = row['sha256'], row['question'].lower()
            if min(row['width'], row['height']) < 1200 or row['sha256'] in banned or key in seen:
                continue
            seen.add(key)
            rows.append(row)
    images = sorted({row['sha256'] for row in rows})
    random.Random(SEED).shuffle(images)
    lookup = {key: 'train' if i < 3400 else 'val' if i < 3825 else 'test' for i, key in enumerate(images)}
    for row in rows:
        row['split'] = lookup[row['sha256']]
        row['group'] = row['sha256']
    audit(rows)
    return sorted(rows, key=lambda r: r['id'])


def prepare_bench(path, expected, banned, seen):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        image = (path.parent / r['image']).resolve()
        if image not in seen:
            seen[image] = sha(image)
        group = seen[image]
        if group != r['image_sha256'] or group not in banned:
            raise ValueError(f'Unexpected benchmark image for {r["id"]}')
        if not 2 <= len(r['options']) <= 4 or r['answer_letter'] not in list('ABCD'[:len(r['options'])]):
            raise ValueError('Invalid options or gold letter')
        rows.append(dict(r, image=str(image), group=group, gold=r['answer_letter']))
    if len(rows) != expected or len({r['id'] for r in rows}) != expected:
        raise ValueError(f'Wrong number of unique questions in {path}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('visualprobe', type=Path)
    parser.add_argument('benchmarks', type=Path, help='Manifest of three JSONL paths')
    parser.add_argument('work', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    banned = set(BLOCKLIST.read_text().split())
    if sha(BLOCKLIST) != 'c90f8d071e5a62c914169c1bb55cb8096739e035b573e482dc702cd362f57e66':
        raise ValueError('Evaluation blocklist changed')
    rows = prepare_vp(args.visualprobe.resolve(), banned, args.workers)
    sets = {name: [r for r in rows if r['split'] == split]
            for name, split in [('train','train'), ('val','val'), ('vp_test','test')]}
    manifest, seen = read(args.benchmarks), {}
    for name, size in SIZES.items():
        if name != 'vp_test':
            sets[name] = prepare_bench(args.benchmarks.parent / manifest[name], size, banned, seen)
    target = args.work / 'data.json'
    if target.exists() and read(target) != sets:
        raise ValueError('Prepared data changed. Use a new run directory.')
    write(target, sets)
    report = dict(audit(rows), data_sha256=sha(target), benchmark_images=len(seen))
    write(args.work / 'audit.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
