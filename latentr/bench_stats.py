"""Paired image-group/Matched-MMVP inference; no GPU or experiment mutation."""

from collections import defaultdict
import numpy as np


def _binary(x):
    if (
        not isinstance(x, (int, float, bool, np.integer, np.floating))
        or not np.isfinite(x)
        or x not in (0, 1)
    ):
        raise ValueError("correctness must be binary")
    return float(x)


def _index(rows):
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("empty rows")
    out = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"]
            or not isinstance(row.get("group"), str)
            or not row["group"]
        ):
            raise ValueError("id/group missing")
        if row["id"] in out:
            raise ValueError("duplicate id")
        out[row["id"]] = row
    return out


def units(native_rows, seed_rows, paired=False):
    base = _index(native_rows)
    if not isinstance(seed_rows, (list, tuple)) or not seed_rows:
        raise ValueError("no policy seeds")
    policies = [_index(rows) for rows in seed_rows]
    ids = sorted(base)
    for rows in policies:
        if set(rows) != set(base):
            raise ValueError("policy/native IDs differ")
        for key in ids:
            if (rows[key]["group"], rows[key].get("pair_id")) != (
                base[key]["group"],
                base[key].get("pair_id"),
            ):
                raise ValueError("policy/native group or pair differs")
    correct = {key: _binary(base[key]["correct"]) for key in ids}
    mean = {}
    stochastic = {}
    for key in ids:
        mean[key] = []
        stochastic[key] = []
        for rows in policies:
            mean[key].append(_binary(rows[key]["mean"]["correct"]))
            val = rows[key]["stochastic"]["correct"]
            if not isinstance(val, (list, tuple)) or len(val) != 8:
                raise ValueError("G8 required")
            stochastic[key].append(np.array([_binary(x) for x in val]))
    if paired:
        pairs = defaultdict(list)
        for key in ids:
            pid = base[key].get("pair_id")
            if pid is None or isinstance(pid, (list, dict)):
                raise ValueError("valid pair_id required")
            pairs[str(pid)].append(key)
        if any(len(keys) != 2 for keys in pairs.values()):
            raise ValueError("MMVP requires exactly2 questions per pair")
        out = []
        groups = []
        for pid in sorted(pairs):
            a, b = pairs[pid]
            out.append(
                [
                    correct[a] * correct[b],
                    float(np.mean(np.array(mean[a]) * np.array(mean[b]))),
                    float(np.mean(np.array(stochastic[a]) * np.array(stochastic[b]))),
                ]
            )
            groups.append("pair:" + pid)
    else:
        out = [
            [correct[key], float(np.mean(mean[key])), float(np.mean(stochastic[key]))]
            for key in ids
        ]
        groups = [base[key]["group"] for key in ids]
    return np.asarray(out, dtype=float), groups


def cluster_ci(delta, groups, replicates=5000, seed=0):
    x = np.asarray(delta, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) == 0 or len(groups) != len(x) or not np.isfinite(x).all():
        raise ValueError("invalid values/groups")
    if type(replicates) is not int or replicates <= 0:
        raise ValueError("replicates must be positiveint")
    if any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("nonempty string groups required")
    keys = sorted(set(groups))
    sums = np.stack([x[np.array([g == key for g in groups])].sum(0) for key in keys])
    counts = np.array([groups.count(key) for key in keys])
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(replicates):
        picks = rng.integers(0, len(keys), size=len(keys))
        samples.append(sums[picks].sum(0) / counts[picks].sum())
    return {
        "estimate": x.mean(0).tolist(),
        "ci95": np.quantile(np.asarray(samples), [0.025, 0.975], axis=0).T.tolist(),
        "n_groups": len(keys),
        "replicates": replicates,
        "seed": seed,
        "unit": "image-SHAgroup or MMVPpair; keep allquestions, trajectories and fixed trainedseeds in resampledgroup; questionweighted ratio",
    }
