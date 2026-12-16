"""CPU-only check of all six FFN stages during a complete model forward."""
import argparse
import json
from pathlib import Path
import sys


def check(src, configs):
    import torch
    from unittest.mock import patch
    sys.path.insert(0, str(src.resolve()))
    from model import Config, Model
    torch.set_num_threads(1)
    result = {}
    for name in ('b_mixed','evo_loss','evo_gradient','evo_random'):
        cfg = json.loads((configs/f'{name}_197_0.0015.json').read_bytes())
        torch.manual_seed(197)
        model = Model(Config(**dict(cfg['model'], seed=197, stage_norm='layer'))).cpu().eval()
        ffn = model.ffn
        seen = []
        errors = []
        def validate(module, args, output):
            x, layer = args
            if count.call_count != len(seen)+1:
                raise ValueError(f"{name} layer {layer} normalization count")
            a, b = module.routes[layer].chunk(2)
            z = x + module.bank(x, a)
            centered = z - z.mean(-1, keepdim=True)
            norm = centered * torch.rsqrt(centered.square().mean(-1,keepdim=True)+1e-6)
            expected = module.bank(norm, b)
            torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
            errors.append((output-expected).abs().max().item())
            seen.append(layer)
        hook = ffn.register_forward_hook(validate)
        with torch.inference_mode(), patch.object(torch.nn.functional, 'layer_norm',
                                                   wraps=torch.nn.functional.layer_norm) as count:
            logits = model(torch.arange(26).reshape(2,13))
            if seen != list(range(6)) or count.call_count != 6 or not torch.isfinite(logits).all():
                raise ValueError('combo stages '+name)
        hook.remove()
        result[name] = dict(layers=seen,layer_norm_calls=count.call_count,max_abs=max(errors))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('configs',type=Path)
    args = p.parse_args()
    print(json.dumps(check(args.src,args.configs)))
