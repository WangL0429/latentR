"""Run with torchrun, sharing a single prepared work directory across local ranks."""
import argparse
from datetime import timedelta
import fcntl
import os
from pathlib import Path
import torch
from torch import distributed as dist

from .model import Model, Views
from .protocol import ARMS, SEED, SIZES, audit, read, sha, write
from .fit import activate, all_children, fit_answer, fit_selector, load, predict


def artifact(path, producer):
    if not path.exists():
        write(path,producer())
    return read(path)


def collect(rows, work, name, compute, chunk=8):
    """Disjoint restartable chunks. Each chunk is published by atomic rename."""
    paths = []
    for i,offset in enumerate(range(0,len(rows),chunk)):
        path = work/'chunks'/name/f'{i:06d}.json'
        paths.append(path)
        if i % dist.get_world_size() == dist.get_rank() and not path.exists():
            part = rows[offset:offset+chunk]
            values = compute(part)
            if set(values) != {r['id'] for r in part}:
                raise ValueError(f'Incomplete {name} chunk {i}')
            write(path,values)
    dist.barrier()
    result = {}
    for path in paths:
        result.update(read(path))
    if len(result) != len(rows) or set(result) != {r['id'] for r in rows}:
        raise ValueError(f'Missing or duplicated {name} rows')
    return result


@torch.no_grad()
def label_routes(model, rows, routes):
    records = {}
    for row in rows:
        key = row['id']
        views = Views(model,row)
        z0 = model.score(row,views.z0,views.grid)['ok']
        z4 = [model.score(row,views.final(route),views.grid)['ok'] for route in routes[key]]
        records[key] = dict(z0=z0,z4=z4)
    return records


def choose(model, rows, routes, work, stage, scope):
    scorer = activate(model,work,stage)
    def compute(part):
        choices = predict(model,scorer,part)
        return {r['id']:routes[r['id']][q] for r,q in zip(part,choices,strict=True)}
    return collect(rows,work,f'choices_{stage}_{scope}',compute)


def run(model, data, work):
    rank = dist.get_rank()
    rows = data['train']
    fit_answer(model,rows,work,'init')
    model.use()
    labels = collect(rows,work,'cells',lambda part:{r['id']:model.tile_labels(r) for r in part})
    if rank == 0:
        fit_selector(model,data,{'train':labels},work,'child')
    dist.barrier()
    del labels
    child = activate(model,work,'child')
    geometry = {}
    for scope in ('train','val'):
        geometry[scope] = collect(data[scope],work,f'children_{scope}',
                                  lambda part:all_children(model,child,part))
    for stage in ('initial','updated'):
        if stage == 'initial':
            model.use()  # Frozen native answerer for the first harm/same/rescue labels.
        else:
            model.use(load(work/'answer_shared.pt')['adapter'])
        outcomes = {}
        for scope in ('train','val'):
            outcomes[scope] = collect(data[scope],work,f'labels_{stage}_{scope}',
                lambda part:label_routes(model,part,geometry[scope]))
        if rank == 0:
            fit_selector(model,data,outcomes,work,stage)
        dist.barrier()
        routes = choose(model,rows,geometry['train'],work,stage,'train')
        if stage == 'initial':
            fixed = routes
            fit_answer(model,rows,work,'shared',routes)
        else:
            fit_answer(model,rows,work,'alternating',routes)
            fit_answer(model,rows,work,'fixed',fixed)
    fit_answer(model,rows,work,'whole')
    for scope in SIZES:
        test = data[scope]
        child = activate(model,work,'child')
        geo = collect(test,work,f'children_{scope}',lambda part:all_children(model,child,part))
        choices = {arm:choose(model,test,geo,work,version,scope)
                   for arm,version in [('fixed','initial'),('alternating','updated')]}
        records = {r['id']:dict(id=r['id'],group=r['group'],gold=r['gold'],answers={},
                              routes={k:v[r['id']] for k,v in choices.items()}) for r in test}
        for arm in ARMS:
            model.use(load(work/f'answer_{arm}.pt')['adapter'])
            def compute(part):
                result = {}
                for r in part:
                    views = Views(model,r)
                    state = views.z0 if arm=='whole' else views.final(choices[arm][r['id']])
                    result[r['id']] = model.score(r,state,views.grid)
                return result
            scores = collect(test,work,f'test_{scope}_{arm}',compute)
            for key,score in scores.items():
                records[key]['answers'][arm] = score
        if rank == 0:
            write(work/f'test_{scope}.json',list(records.values()))
            print('TEST_COMPLETE',scope,len(records),flush=True)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--model',type=Path,required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    audit_file = read(work/'audit.json')
    if sha(work/'data.json') != audit_file['data_sha256']:
        raise ValueError('Prepared data changed')
    data = read(work/'data.json')
    audit(data['train']+data['val']+data['vp_test'])
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',timeout=timedelta(hours=6))
    try:
        if dist.get_world_size() not in (1,2,4):
            raise ValueError('Use 1, 2 or 4 local workers')
        if dist.get_rank()==0:
            lock = (work/'train.lock').open('a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            src = Path(__file__).resolve().parent
            source = {p.name:sha(p) for p in src.glob('*.py')}
            source['lora'] = sha(src.parent/'latentr/lora.py')
            signature = dict(source=source,model=str(args.model.resolve()),data=audit_file['data_sha256'],
                             weights={p.name:sha(p) for p in sorted(args.model.glob('*.safetensors'))},
                             config={p.name:sha(p) for p in sorted(args.model.glob('*.json'))})
            if not signature['weights'] or artifact(work/'inputs.json',lambda:signature) != signature:
                raise ValueError('Missing weights or changed inputs. Start a new work directory.')
        dist.barrier()
        torch.manual_seed(SEED)
        model = Model(args.model,torch.device('cuda',local))
        run(model,data,work)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
