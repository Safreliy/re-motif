"""Physical storage: one copy per used block; gather transient GEMM operands per layer."""
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from . import triplet


class Bank(nn.Module):
    def __init__(self, wi, bi, wo, addresses, gains=None):
        super().__init__()
        for name, tensor in zip(('wi', 'bi', 'wo'), (wi, bi, wo)):
            self.register_parameter(name, nn.Parameter(tensor, requires_grad=False))
        self.register_buffer('addresses', addresses)
        self.register_buffer('gains', gains)


class Gather(nn.Module):
    def __init__(self, bank, layer, bias=None):
        super().__init__()
        # Keep a single owner of the tensors in state_dict and the optimizer.
        object.__setattr__(self, 'bank', bank)
        self.layer = layer
        self.bias = bias

    def forward(self, x):
        b = self.bank
        idx = b.addresses[self.layer].long()
        if self.bias is None:
            return F.linear(x, b.wi.index_select(0,idx).flatten(0,1),
                            b.bi.index_select(0,idx).flatten())
        out = b.wo.index_select(0,idx)
        if b.gains is not None:
            out.mul_(b.gains[self.layer,:,None,None])
        return F.linear(x, out.flatten(0,1).T, self.bias)


def attach(model, bank):
    model.bank = bank
    for i,l in enumerate(model.encoder.layer):
        l.intermediate.dense = Gather(bank,i)
        l.output.dense = Gather(bank,i,l.output.dense.bias)
    return model.eval()


@torch.no_grad()
def pack(model, routes, gains=None):
    """Consumes a dense original (or reordered original), prior to bake."""
    if hasattr(model,'bank'):
        raise ValueError("already packed")
    layers = model.encoder.layer
    r = torch.as_tensor(routes, dtype=torch.long, device=next(model.parameters()).device)
    if r.ndim != 2 or len(r) != len(layers) or r.numel() > 32767 or r.min()<0 or r.max()>=r.numel():
        raise ValueError("bad addresses")
    ids, addresses = r.unique(sorted=True,return_inverse=True)
    tensors = []
    for k in range(3):
        all_rows = torch.stack([triplet(l)[k] for l in layers])
        blocks = all_rows.flatten(0,1).unflatten(0,(r.numel(),-1))
        tensors.append(blocks.index_select(0,ids))
        del blocks, all_rows
    if gains is not None:
        gains = torch.as_tensor(gains,device=r.device,dtype=tensors[0].dtype)
        if gains.shape!=r.shape or not gains.isfinite().all():
            raise ValueError('invalid gains')
    return attach(model, Bank(*tensors, addresses.reshape_as(r).short(),gains))


def storage(model):
    b = model.bank
    counts = torch.bincount(b.addresses.flatten().long())
    layer_mask = torch.stack([torch.bincount(row.long(),minlength=len(counts))>0 for row in b.addresses])
    bank_bytes = sum(p.nbytes for p in b.parameters())
    per = bank_bytes//len(counts)
    rest = sum(t.nbytes for name,t in model.state_dict().items() if not name.startswith('bank.'))
    gain_bytes = 0 if b.gains is None else b.gains.nbytes
    return dict(nonbank=rest,gains=gain_bytes, bank=bank_bytes, private=int((counts==1).sum())*per,
                shared=bank_bytes-int((counts==1).sum())*per,
                addresses=b.addresses.nbytes, unique=len(counts), calls=b.addresses.numel(),
                multiplicities=torch.bincount(counts).tolist(),
                within_layer_repeats=b.addresses.numel()-int(layer_mask.sum()),
                cross_layer_repeats=int(layer_mask.sum())-len(counts),
                original_dense=rest+per*b.addresses.numel(),
                packed=rest+bank_bytes+b.addresses.nbytes+gain_bytes)


def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def save(model, tokenizer, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    path = folder/'bank.pt'
    torch.save(model.state_dict(), path)
    files = {p.name:dict(sha256=sha(p),size=p.stat().st_size) for p in folder.iterdir()
             if p.is_file() and p.name != 'manifest.json'}
    manifest = dict(storage=storage(model), files=files)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest


def load(folder, device='cuda'):
    """Offline reconstruction. Config, tokenizer, and compact state only, no base."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    folder = Path(folder)
    manifest = json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    for name,meta in manifest['files'].items():
        if sha(folder/name)!=meta['sha256']:
            raise ValueError(f'bad hash: {name}')
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    cfg = AutoConfig.from_pretrained(folder,local_files_only=True)
    state = torch.load(folder/'bank.pt', weights_only=True, map_location='cpu', mmap=True)
    model = AutoModel.from_config(cfg, dtype=state['bank.wi'].dtype, attn_implementation="sdpa")
    bank = Bank(*(state['bank.'+key] for key in ('wi','bi','wo','addresses')),gains=state.get('bank.gains'))
    attach(model,bank)
    model.load_state_dict(state,strict=True,assign=True)
    return model.to(device).eval(), tokenizer
