import hashlib, json


def read(path):
    return json.loads(path.read_text())


def partial_path(path):
    return path.with_suffix(path.suffix + ".partial")


def save(path, item):
    tmp = partial_path(path)
    tmp.write_text(
        json.dumps(item, ensure_ascii=False, indent=1, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(params):
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
