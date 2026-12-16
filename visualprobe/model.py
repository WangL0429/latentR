"""Frozen Qwen vision, question-conditioned routing and a fresh answer forward."""
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from latentr import lora
from .protocol import CAP, SEED, box, children, crop_steps, match


def image(row):
    with Image.open(row['image']) as source:
        return source.convert('RGB')


def question(row):
    if 'answer_letter' not in row:
        return row['question'] + '\nAnswer with a short phrase directly.'
    options = '\n'.join(f'{chr(65+i)}. {v}' for i, v in enumerate(row['options']))
    return row['question'] + '\nOptions:\n' + options + "\nAnswer with the option's letter from the given choices directly."


def head(outputs, device):
    return nn.Sequential(nn.LayerNorm(7168, elementwise_affine=False), nn.Linear(7168, outputs)).to(device)


class Model:
    def __init__(self, path, device):
        self.device = device
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True, use_fast=False,
                                                   min_pixels=65536, max_pixels=CAP)
        self.tok = self.proc.tokenizer
        self.tok.padding_side = 'left'
        self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
        ).to(device).eval().requires_grad_(False)
        self.core = self.net.model
        self.lm = self.core.language_model
        self.img = self.net.config.image_token_id
        self.eos = self.tok.convert_tokens_to_ids('<|im_end|>')
        self.stops = {self.eos, self.tok.convert_tokens_to_ids('<|endoftext|>')}
        self.vocab = self.net.lm_head.weight.detach().float()
        self.letters = [self.tok.encode(c, add_special_tokens=False) for c in 'ABCD']
        assert len(self.lm.layers) == 28 and all(len(x) == 1 for x in self.letters)
        torch.manual_seed(SEED)
        self.mods = lora.attach(self.lm, r=8, alpha=16)
        self.params = lora.lora_parameters(self.mods)
        self.initial = self.snapshot()
        self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.tiles = torch.tensor([children(q) for q in range(4)], device=device)

    def snapshot(self):
        return [p.detach().cpu().clone() for p in self.params]

    @torch.no_grad()
    def use(self, adapter=None, train=False):
        self.net.eval()
        lora.set_enabled(self.mods, adapter is not None)
        if adapter is not None:
            for p, value in zip(self.params, adapter, strict=True):
                if p.shape != value.shape:
                    raise ValueError('Invalid adapter shape')
                p.copy_(value)
        self.lm.train(train)
        for p in self.params:
            p.requires_grad_(train)
            p.grad = None

    def prompt(self, row, question_first):
        items = [{'type': 'text', 'text': question(row)}, {'type': 'image'}]
        if not question_first:
            items.reverse()
        return self.proc.apply_chat_template([{'role':'user', 'content':items}], tokenize=False,
                                             add_generation_prompt=True)

    def thumbnails(self, rows, crops=None):
        views = []
        for i, row in enumerate(rows):
            im = image(row)
            if crops is not None:
                im = im.crop(box(im.size, 2, crops[i]))
            views.append(im.resize((448, 448), Image.Resampling.BICUBIC))
        batch = self.proc(text=[self.prompt(r, True) for r in rows], images=views,
                          return_tensors='pt', padding=True).to(self.device)
        mask = batch.input_ids.eq(self.img)
        if not mask.sum(1).eq(256).all() or batch.image_grid_thw.tolist() != [[1,32,32]] * len(rows):
            raise ValueError('Invalid thumbnail grid')
        states = self.core(**batch, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
        def pool(x):
            return x[mask].float().reshape(len(rows), 4, 4, 4, 4, 3584).mean((2,4)).reshape(len(rows),16,3584)
        return torch.cat([pool(states[i]) for i in (21,28)], -1)

    def logits(self, scorer, rows, child=False, crops=None):
        x = self.thumbnails(rows, crops)
        if child:
            return scorer(x).squeeze(-1)
        return scorer(x[:, self.tiles].mean(2))

    @torch.no_grad()
    def tile_labels(self, row):
        im = image(row)
        views = [im] + [im.crop(box(im.size,4,i)) for i in range(16)]
        views = [v.resize((448,448), Image.Resampling.BICUBIC) for v in views]
        batch = self.proc(text=[self.prompt(row, True)]*17, images=views, return_tensors='pt').to(self.device)
        result = self.net.generate(**batch, max_new_tokens=12, do_sample=False, temperature=None,
                                   top_p=None, top_k=None, output_scores=True, return_dict_in_generate=True)
        seq = result.sequences[:,batch.input_ids.size(1):]
        logp = torch.stack([s.float().log_softmax(-1).gather(1,seq[:,i:i+1]).squeeze(1)
                            for i,s in enumerate(result.scores)],1).tolist()
        views = []
        for ids, scores in zip(seq.tolist(), logp, strict=True):
            n = next((i for i,t in enumerate(ids) if t in self.stops),len(ids))
            pred = self.tok.decode(ids[:n],skip_special_tokens=True).strip()
            views.append(dict(pred=pred,ok=match(pred,row['gold']),conf=sum(scores[:n])/n if n else None))
        if len(views) != 17:
            raise ValueError('Expected thumbnail and 16 cells')
        return views

    @torch.no_grad()
    def encode(self, im, cap=CAP):
        inputs = self.proc.image_processor(images=[im], max_pixels=cap, return_tensors='pt').to(self.device)
        grid = inputs.image_grid_thw
        t,h,w = grid[0].tolist()
        assert t == 1 and h%2 == w%2 == 0
        x = self.core.get_image_features(inputs.pixel_values,grid)
        if isinstance(x,(tuple,list)):
            x, = x
        return x.reshape(h//2,w//2,-1), grid

    def inputs(self, row, state, grid, suffix=()):
        token = self.proc.image_token
        text = self.prompt(row,False).replace(token,token*(state.size(0)*state.size(1)))
        ids = self.tok([text],return_tensors='pt').input_ids.to(self.device)
        length = ids.size(1)
        if len(suffix):
            ids = torch.cat([ids,ids.new_tensor([list(suffix)])],1)
        mask = torch.ones_like(ids)
        pos = self.core.get_rope_index(input_ids=ids,attention_mask=mask,image_grid_thw=grid)[0]
        x = self.net.get_input_embeddings()(ids)
        x[ids.eq(self.img)] = state.flatten(0,1).to(x.dtype)
        return x, pos, mask, length

    def loss(self,row,state,grid):
        target = self.tok.encode(row['gold'].strip(),add_special_tokens=False) + [self.eos]
        if len(target)<2 or (self.stops | {self.img}).intersection(target[:-1]):
            raise ValueError('Invalid answer token')
        x,pos,mask,length = self.inputs(row,state,grid,target[:-1])
        hidden = self.lm(inputs_embeds=x,position_ids=pos,attention_mask=mask,
                         use_cache=False,return_dict=True).last_hidden_state[0,length-1:]
        return F.cross_entropy(hidden.float() @ self.vocab.T, torch.tensor(target,device=self.device))

    @torch.no_grad()
    def score(self,row,state,grid):
        choice = 'answer_letter' in row
        suffix = [] if choice else [self.tok.encode('a',add_special_tokens=False)[0]]*12
        x,pos,mask,n = self.inputs(row,state,grid,suffix)
        output = self.lm(inputs_embeds=x[:,:n],position_ids=pos[:,:,:n],attention_mask=mask[:,:n],
                         use_cache=not choice,return_dict=True)
        if choice:
            ids = [v[0] for v in self.letters[:len(row['options'])]]
            scores = self.vocab[ids] @ output.last_hidden_state[0,-1].float()
            if not scores.isfinite().all():
                raise ValueError('Invalid option logits')
            pred = 'ABCD'[int(scores.argmax())]
            return dict(pred=pred,ok=int(pred==row['gold']))
        generated = []
        for step in range(12):
            token = int((self.vocab @ output.last_hidden_state[0,-1].float()).argmax())
            if token in self.stops:
                break
            generated.append(token)
            if step < 11:
                i = n+step
                output = self.lm(input_ids=mask.new_tensor([[token]]),position_ids=pos[:,:,i:i+1],
                                 attention_mask=mask[:,:i+1],past_key_values=output.past_key_values,
                                 use_cache=True,return_dict=True)
        pred = self.tok.decode(generated,skip_special_tokens=True).strip()
        return dict(pred=pred,ok=match(pred,row['gold']))


class Views:
    """Cache only within this image. The answer LM never receives acquisition K/V."""
    def __init__(self, model, row, init=False):
        self.model = model
        self.image = image(row)
        self.z0,self.grid = model.encode(self.image,1048576 if init else CAP)
        self.cached = {}

    @torch.no_grad()
    def final(self, route):
        z = self.z0.clone()
        h,w = z.shape[:2]
        for action in crop_steps(*route):
            if action not in self.cached:
                crop = self.image.crop(box(self.image.size,*action))
                zoom = crop.resize((w*28,h*28),Image.Resampling.BICUBIC)
                features,grid = self.model.encode(zoom)
                if not torch.equal(grid,self.grid):
                    raise ValueError('Zoom grid mismatch')
                x0,y0,x1,y1 = box((w,h),*action)
                pooled = F.adaptive_avg_pool2d(features.permute(2,0,1).float(),(y1-y0,x1-x0))
                self.cached[action] = (x0,y0,x1,y1,pooled.permute(1,2,0).contiguous())
            x0,y0,x1,y1,aligned = self.cached[action]
            dst = z[y0:y1,x0:x1]
            dst.copy_(dst.float().lerp(aligned,.5))
        return z
