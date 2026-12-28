"""Compare one entire native validation window with Transformers, CPU in FP32."""
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding,
)
from capture import N, block, mlp, rms, verify


@torch.inference_mode()
def compare(d):
    verify(d)
    torch.set_num_threads(3)
    cfg = Qwen3Config.from_pretrained(d, local_files_only=True)
    cfg._attn_implementation = 'sdpa'
    a = torch.load(d/'activation.pt', weights_only=True, map_location='cpu')
    ids = a['ids'][48:49]
    with safe_open(d/'model.safetensors', framework='pt', device='cpu') as f:
        y = h = f.get_tensor('model.embed_tokens.weight')[ids[:,:-1]].float()
        pos = torch.arange(N).unsqueeze(0)
        rotary = Qwen3RotaryEmbedding(cfg)(h, pos)
        for layer in range(cfg.num_hidden_layers):
            name = f'model.layers.{layer}.'
            with torch.device('meta'):
                ref = Qwen3DecoderLayer(cfg,layer)
            params = {k[len(name):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(name)}
            ref.load_state_dict(params, strict=True, assign=True)
            y = ref.eval()(y,position_ids=pos,position_embeddings=rotary)
            h, z, weights = block(f,h,layer)
            h = h+mlp(z,*weights)
        norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        weight = f.get_tensor('model.norm.weight').float()
        norm.load_state_dict({'weight':weight})
        y, h = norm(y), rms(h,weight)
        logits = torch.cat([y[0] @ piece.float().T
                            for piece in f.get_tensor('lm_head.weight').split(4096)], 1)
    loss = F.cross_entropy(logits,ids[0,1:]).item()
    measured = json.loads(Path(__file__).with_name('results.json').read_text())['language']
    nll = measured['original']['mean_nll_by_article'][0]
    rel = ((h-y).norm()/y.norm()).item()
    print('hidden relative L2',rel,'reference NLL',loss,'measured NLL',nll,flush=True)
    assert rel < 1e-4 and abs(loss-nll) < 1e-4
    return {'native_window':0,'hidden_relative_l2':rel,'transformers_nll':loss,'measured_nll':nll}


if __name__ == '__main__':
    Path(__file__).with_name('parity.json').write_text(
        json.dumps(compare(Path(sys.argv[1])),indent=2)+'\n', encoding='utf-8', newline='\n')
