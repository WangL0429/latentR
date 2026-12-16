"""Optimization for the answer LoRA, child policy and two first-quadrant policies."""
import math
import torch
from torch import distributed as dist
from torch.nn import functional as F

from .model import Views, head
from .protocol import SEED, batches, children, pairs, rate


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def save(path, state):
    temp = path.with_suffix('.partial')
    torch.save(state, temp)
    temp.replace(path)


def reduce(params):
    grads = [p.grad for p in params]
    if any(g is None for g in grads):
        raise RuntimeError('Missing LoRA gradient')
    packed = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(packed)
    for g, block in zip(grads, packed.split([g.numel() for g in grads]), strict=True):
        g.copy_(block.view_as(g))


def fit_answer(model, rows, work, arm, routes=None):
    rank, world = dist.get_rank(), dist.get_world_size()
    init = arm == 'init'
    epochs = {'init': (1,2,3), 'whole': (1,2), 'shared': (1,), 'fixed': (2,), 'alternating': (2,)}[arm]
    if (routes is None) != (init or arm == 'whole'):
        raise ValueError('Only latent arms take routes')
    path = work / f'answer_{arm}.pt'
    cursor = work / f'progress_{arm}.pt'
    nsteps = len(batches(len(rows),1,init))
    total = nsteps * (3 if init else 2)
    if path.exists():
        if load(path)['step'] != nsteps * epochs[-1]:
            raise ValueError('Incomplete checkpoint')
        return
    resumed = cursor.exists()
    source = cursor if resumed else work / ('answer_shared.pt' if epochs[0] == 2 else 'answer_init.pt')
    state = load(source) if resumed or not init else None
    model.use(state['adapter'] if state else model.initial, train=True)
    opt = torch.optim.AdamW(model.params, lr=1e-4, weight_decay=0 if init else .01)
    step = 0
    if resumed or epochs[0] == 2:
        opt.load_state_dict(state['optimizer'])
        step = state['step']
        if not resumed and step != nsteps:
            raise ValueError('Continuation must inherit the first epoch')
    del state
    for epoch in epochs:
        order = batches(len(rows),epoch,init)
        for i, indices in enumerate(order,1):
            current = (epoch-1)*nsteps + i
            if current <= step:
                continue
            opt.param_groups[0]['lr'] = 1e-4 * rate(current,total,init)
            opt.zero_grad(set_to_none=True)
            for idx in indices[rank::world]:
                row = rows[idx]
                views = Views(model,row,init=init)
                z = views.z0 if routes is None else views.final(routes[row['id']])
                loss = model.loss(row,z,views.grid)
                (loss/len(indices)).backward()
                del loss, views, z
            reduce(model.params)
            norm = torch.nn.utils.clip_grad_norm_(model.params,1.,error_if_nonfinite=True)
            opt.step()
            step = current
            if rank == 0 and (i == nsteps or step % 16 == 0):
                save(cursor,dict(adapter=model.snapshot(),optimizer=opt.state_dict(),step=step))
                print('answer',arm,epoch,step,'grad',float(norm),flush=True)
            if i == nsteps or step % 16 == 0:
                dist.barrier()
    assert step == epochs[-1]*nsteps
    if rank == 0:
        cursor.replace(path)
    dist.barrier()


def quadrant_score(logits):
    probability = logits.softmax(-1)
    return probability[...,2] - probability[...,0]


def selector_loss(logits, targets, stage):
    if stage == 'child':
        y = torch.tensor(targets,device=logits.device,dtype=torch.float32)
        if not y.any(-1).all():
            raise ValueError('Missing positive tile')
        return -((y/y.sum(-1,keepdim=True))*logits.log_softmax(-1)).sum()
    if stage == 'initial':
        y = torch.tensor(targets,device=logits.device,dtype=torch.long)
        return F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum')/4
    losses = []
    for scores, ordered in zip(quadrant_score(logits),targets,strict=True):
        idx = torch.tensor(ordered,device=scores.device)
        losses.append(F.softplus((scores[idx[:,1]]-scores[idx[:,0]])/.5).mean())
    return torch.stack(losses).sum()


@torch.no_grad()
def predict(model, scorer, rows):
    result = []
    for start in range(0,len(rows),8):
        scores = quadrant_score(model.logits(scorer,rows[start:start+8]))
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite quadrant score')
        result.extend(scores.argmax(-1).tolist())
    return result


def activate(model, work, stage, train=False):
    checkpoint = load(work/f'{stage}.pt')
    model.use(checkpoint['adapter'],train=train)
    scorer = head(1 if stage=='child' else 3,model.device)
    scorer.load_state_dict(checkpoint['head'])
    return scorer.train(train)


@torch.no_grad()
def all_children(model, scorer, rows):
    routes = {}
    for start in range(0,len(rows),8):
        batch = rows[start:start+8]
        for row in batch:
            routes[row['id']] = []
        for q in range(4):
            logits = model.logits(scorer,batch,child=True,crops=[q]*len(batch))
            pick = logits[:,model.tiles].logsumexp(-1).argmax(-1).tolist()
            for row,i in zip(batch,pick,strict=True):
                routes[row['id']].append([q,children(q)[i]])
    return routes


def initial_quadrant_head(model):
    """Match the original fresh process: attach LoRA, load child weights, then initialize the head."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        # Only the A matrices consumed CPU randomness in latentr.lora.attach.
        for a in model.initial[::2]:
            torch.nn.init.kaiming_uniform_(torch.empty_like(a, device='cpu'), a=math.sqrt(5))
        return head(3, model.device)


def fit_selector(model, data, labels, work, stage):
    """Single-device training. Select by held-out Z4 accuracy, earlier epoch on ties."""
    path = work/f'{stage}.pt'
    if path.exists():
        return
    torch.manual_seed(SEED)
    child = stage == 'child'
    if child:
        model.use(model.initial,train=True)
        scorer = head(1,model.device)
    elif stage == 'initial':
        model.use(load(work/'child.pt')['adapter'],train=True)
        scorer = initial_quadrant_head(model)
    else:
        scorer = activate(model,work,'initial',train=True)
    targets = {}
    for row in data['train']:
        key = row['id']
        label = labels['train'][key]
        if child:
            values = [v['ok'] for v in label[1:]]
            if len(values) != 16:
                raise ValueError('Incomplete cell scores')
            if any(values):
                targets[key] = values
        elif stage == 'initial':
            targets[key] = [1+value-label['z0'] for value in label['z4']]
        else:
            ordered = pairs(label['z4'])
            if ordered:
                targets[key] = ordered
    rows = [r for r in data['train'] if r['id'] in targets]
    if not rows:
        raise ValueError('No eligible training questions')
    print(stage,'supervised questions',len(rows),flush=True)
    opt = torch.optim.AdamW([{'params':model.params},{'params':scorer.parameters()}],weight_decay=.01)
    rng = torch.Generator().manual_seed(SEED)
    steps = math.ceil(len(rows)/32)
    best, history = None, []
    for epoch in range(1,4):
        gen = rng if child else torch.Generator().manual_seed(SEED+epoch-1)
        order = torch.randperm(len(rows),generator=gen).tolist()
        target = work/f'{stage}_{epoch}.pt'
        if target.exists():
            state = load(target)
            model.use(state['adapter'],train=True)
            scorer.load_state_dict(state['head'])
            opt.load_state_dict(state['optimizer'])
        else:
            model.lm.train()
            scorer.train()
            for i,start in enumerate(range(0,len(rows),32),1):
                batch = [rows[j] for j in order[start:start+32]]
                opt.zero_grad(set_to_none=True)
                factor = rate((epoch-1)*steps+i,3*steps)
                for group,lr in zip(opt.param_groups,(1e-4,1e-3),strict=True):
                    group['lr'] = lr * factor
                for offset in range(0,len(batch),8):
                    part = batch[offset:offset+8]
                    logits = model.logits(scorer,part,child=child)
                    loss = selector_loss(logits,[targets[r['id']] for r in part],stage)
                    (loss/len(batch)).backward()
                if stage == 'updated':
                    torch.nn.utils.clip_grad_norm_(model.params+list(scorer.parameters()),1.,error_if_nonfinite=True)
                opt.step()
            model.net.eval()
            scorer.eval()
            correct = None
            if not child:
                chosen = predict(model,scorer,data['val'])
                correct = sum(labels['val'][r['id']]['z4'][q] for r,q in zip(data['val'],chosen,strict=True))
            state = dict(epoch=epoch,correct=correct,adapter=model.snapshot(),optimizer=opt.state_dict(),
                         head={k:v.detach().cpu() for k,v in scorer.state_dict().items()})
            save(target,state)
        history.append(state['correct'])
        print(stage,epoch,'val_correct',state['correct'],flush=True)
        if child or best is None or state['correct'] > history[best-1]:
            best = epoch
        del state
    state = load(work/f'{stage}_{best}.pt')
    del state['optimizer']
    save(path,dict(state,history=history,questions=len(rows)))
