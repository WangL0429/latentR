"""Recompute paired intervals from either release records or original four-shard outputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from latentr.bench_stats import cluster_ci
from .protocol import ARMS, SIZES, audit, read, write, match, crop_steps


def summarize(rows, records):
    expected = {r['id']: r for r in rows}
    actual = {r['id']: r for r in records}
    if len(actual) != len(records) or len(expected) != len(rows) or actual.keys() != expected.keys():
        raise ValueError('Missing, duplicate or unexpected predictions')
    outcomes, groups, changed = [], [], 0
    for key, row in expected.items():
        rec = actual[key]
        if rec['group'] != row['group'] or rec['gold'] != row['gold'] or set(rec['answers']) != set(ARMS):
            raise ValueError(f'Identity or arm mismatch for {key}')
        bits = []
        for arm in ARMS:
            item = rec['answers'][arm]
            ok = int(item['pred']==row['gold']) if 'answer_letter' in row else match(item['pred'],row['gold'])
            if ok != item['ok']:
                raise ValueError(f'Wrong scoring for {key}')
            bits.append(ok)
        for arm in ('fixed','alternating'):
            crop_steps(*rec['routes'][arm])
        changed += rec['routes']['fixed'] != rec['routes']['alternating']
        groups.append(row['group'])
        outcomes.append(bits)
    correct = np.asarray(outcomes)
    whole,fixed,alt = correct.T
    ci = cluster_ci(np.column_stack([alt-whole,alt-fixed])*100,groups,5000,0)
    return dict(n=len(rows),image_groups=len(set(groups)),correct=dict(zip(ARMS,correct.sum(0).tolist())),
                changed_routes=changed,rescued=int(((whole==0)&(alt==1)).sum()),
                spoiled=int(((whole==1)&(alt==0)).sum()),delta_pp=ci['estimate'][0],ci95=ci['ci95'][0],
                vs_fixed_pp=ci['estimate'][1],vs_fixed_ci95=ci['ci95'][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--records',type=Path,help='Original directory containing test_<scope>_<rank>.json')
    parser.add_argument('--check-reference',action='store_true')
    args = parser.parse_args()
    data = read(args.work/'data.json')
    audit(data['train']+data['val']+data['vp_test'])
    results = {}
    for scope,n in SIZES.items():
        if len(data[scope]) != n:
            raise ValueError(f'Incorrect size for {scope}')
        if args.records:
            records = [row for i in range(4) for row in read(args.records/f'test_{scope}_{i}.json')]
        else:
            records = read(args.work/f'test_{scope}.json')
        results[scope] = summarize(data[scope],records)
        print(scope, json.dumps(results[scope]))
    if args.check_reference:
        ref = read(Path(__file__).resolve().parents[1]/'results/visualprobe/summary.json')
        if results != ref['datasets']:
            raise ValueError('Results do not exactly match the archived reference')
    write(args.work/'paired_metrics.json',results)


if __name__ == '__main__':
    main()
