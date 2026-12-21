"""Matched DP6 and A non-routed weights; retain the audited v2 scoring functions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
from . import jointdev as j

if Path(__file__).with_name('final_a_v2.py').exists():
    from . import final_a_v2 as v2
else:
    from . import final_a as v2

V2_SHA = 'aec857034d4870c8b18c4b14fab2aaee8a410cd19eb2e97d97ae194e59f4ab32'
PROFILES = ('dd5','dh5')


def dense(profile):
    if profile not in PROFILES:
        raise ValueError(profile)
    return [4 if i==1 else 5 for i in range(40)] if profile=='dd5' else list(j.DENSE)


def head_bits(profile):
    if profile not in PROFILES:
        raise ValueError(profile)
    return 5 if profile=='dh5' else 4


def mixer_bits(profile):
    if profile not in PROFILES:
        raise ValueError(profile)
    return 4


def fingerprint(module,exclude_prefixes=()):
    """Hash parameters and buffers excluding routed experts, in bounded chunks."""
    import torch
    digest = hashlib.sha256()
    state = dict(module.state_dict())
    state.update(module.named_buffers())
    for name,value in sorted(state.items()):
        if name.startswith(('mlp.experts.',*exclude_prefixes)):
            continue
        header = [name,str(value.dtype),list(value.shape)]
        digest.update(json.dumps(header,separators=(',',':')).encode())
        raw = value.detach().reshape(-1).contiguous().view(torch.uint8)
        for part in raw.split(8<<20):
            digest.update(part.cpu().numpy())
    return digest.hexdigest()


def signatures(m,head):
    return dict(embed=fingerprint(m.embed_tokens),head=fingerprint(head),
                mixer=fingerprint(m.hyper_connection_mixer),rotary=fingerprint(m.rotary_emb),
                layers=[fingerprint(layer) for layer in m.layers])


def specs(recipe,profile):
    dense(profile)
    if recipe.get('profile',profile)!=profile:
        raise ValueError('recipe profile')
    if recipe.get('seed') is None:
        if recipe['model']!='dp6_'+profile or recipe.get('layers'):
            raise ValueError('DP6 recipe')
        return []
    return v2.validate(recipe)


def assemble(recipe,emit,profile,*,original=None,recipe_sha=None):
    from . import bench
    j.checked(Path(v2.__file__),V2_SHA)
    j.checked(v2.DP,j.PROTECTED)
    hybrid = specs(recipe,profile)
    a = argparse.Namespace(root=v2.ROOT,scheme='uniform',quota=96,dp=v2.DP,hybrid=hybrid,
        cpu=False,hot3=False,mixed_hot=True,hot=65536,protect=None)
    banks,events,roles = [],{},[]
    def observe(event,**values):
        if event=='hybrid':
            banks.append(values)
        events[event] = values
        emit(event,**values)
    pack = bench.Packed
    def packed(w,bits,**kwargs):
        if w.numel()==508559360:
            embed = kwargs.get('embed',False)
            roles.append('embed' if embed else 'head')
            bits = 3 if embed else head_bits(profile)
        return pack(w,bits,**kwargs)
    start = bench.now()
    with (patch.object(bench,'choose',return_value=dict(dense=dense(profile),selected=None)),
          patch.object(bench,'Packed',packed)):
        m,head = (original or bench.assemble)(a,observe)
    if hybrid:
        v2.check_banks(recipe,banks,40)
    expected = (14208361684 if profile=='dd5' else 14215570644)-(154240 if hybrid else 0)
    plan,loaded = events['plan'],events['loaded']
    if (roles!=['embed','head'] or m.embed_tokens.bits!=3 or head.bits!=head_bits(profile)
            or plan['dense']!=dense(profile) or plan['dp_sha']!=j.PROTECTED
            or plan['hot_sha']!=j.HOT or plan['train_sha']!=j.TRAIN or plan['exact_rows']!=65536
            or loaded['ple_cpu_mmap'] or loaded['weight_storage']!=expected
            or loaded['cuda_weights']!=expected or loaded['ple_cuda']!=2651209946
            or loaded['routed']!=(9906634338 if hybrid else 9906788578)):
        raise ValueError('profile assembly')
    hashes = signatures(m,head)
    if 'nonrouted' in recipe and recipe['nonrouted']!=hashes:
        raise ValueError('non-routed SHA')
    emit('assembly',duration=bench.now()-start,profile=profile,model=recipe['model'],
         bank_seed=recipe['seed'],recipe_sha=recipe_sha,runner_sha=j.sha(Path(__file__).read_bytes()),
         scoring_sha=V2_SHA,nonrouted=hashes,embed=3,head=head.bits,
         **{k:recipe[k] for k in ('prefix_seed','init_seed','train_seed','prefix_kind',
                                  'prefix_layers','train_layers','replaced_layers') if k in recipe})
    return m,head


def run(args):
    import torch
    from tokenizers import Tokenizer
    from mosaic20.teacher.evaluate import examples
    from . import bench
    recipe = json.loads(j.checked(args.recipe,args.sha))
    profile = recipe['profile']
    hybrid = specs(recipe,profile)
    if args.audit_frozen and 'nonrouted' not in recipe:
        raise ValueError('pinned signatures required')
    if args.audit_frozen and recipe['dev_only']:
        raise ValueError('dev recipe')
    j.checked(v2.DP,j.PROTECTED)
    out = Path('summaries')/args.tag
    if list(out.parent.glob(args.tag+'.*.jsonl')) or out.with_suffix('.jsonl').exists():
        raise FileExistsError(out)
    if args.generate:
        argv = ['bench','--tag',args.tag,'--scheme','uniform','--mixed-hot','--hot','65536',
                '--dp',str(v2.DP),'--docs','0','--decode','256']
        if hybrid:
            argv += ['--hybrid',*hybrid]
        original = bench.assemble
        def generate_model(a,emit):
            return assemble(recipe,emit,profile,original=original,recipe_sha=args.sha)
        with patch.object(bench,'assemble',generate_model), patch.object(sys,'argv',argv):
            return bench.main()

    torch.manual_seed(19)
    tokpath = v2.ROOT/'model/tokenizer.json'
    tok = Tokenizer.from_file(str(tokpath))
    tok.no_padding()
    tok.no_truncation()
    if [tok.encode(c,add_special_tokens=False).ids for c in 'ABCD']!=[[32],[33],[34],[35]]:
        raise ValueError('letters')
    data = v2.datasets(args.dev_check,tok,examples,args.ppl_only)
    start = time.monotonic()
    def emit(event,**values):
        print(json.dumps(dict(event=event,elapsed=time.monotonic()-start,**values),
                         default=str,allow_nan=False),file=log,flush=True)
        print(event,flush=True)
    with torch.inference_mode(),out.with_suffix('.meta.jsonl').open('x') as log:
        emit('start',model=recipe['model'],bank_seed=recipe['seed'],args=vars(args),hybrid=hybrid,seed=19)
        emit('inputs',files={k:j.sha((v2.DATA/(k+'.jsonl')).read_bytes()) for k in data},
             letters=[32,33,34,35],runner_sha=j.sha(Path(__file__).read_bytes()),
             tokenizer_sha=j.sha(tokpath.read_bytes()))
        m,head = assemble(recipe,emit,profile,recipe_sha=args.sha)
        for key,rows in data.items():
            meter = None
            if key=='dev':
                from mosaic20.controls.route_cost import RouteCost
                meter = RouteCost(m)
            v2.score(bench,m,head,{key:rows},recipe,out,emit,args.dev_check)
            if meter is not None:
                mac = meter.finish()
                if (mac['tokens']!=4608 or mac['calls_per_layer']!=18 or len(mac['layers'])!=40
                        or mac['routed_bytes']!=(9906634338 if hybrid else 9906788578)):
                    raise ValueError('routed MAC')
                emit('route_cost',**mac)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--recipe',required=True,type=Path)
    p.add_argument('--sha',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--ppl-only',action='store_true')
    gate = p.add_mutually_exclusive_group(required=True)
    for mode in ('dev-check','audit-frozen','generate'):
        gate.add_argument('--'+mode,action='store_true')
    args = p.parse_args()
    if not args.tag.isidentifier() or (args.generate and args.ppl_only):
        p.error('invalid tag or mode')
    run(args)
