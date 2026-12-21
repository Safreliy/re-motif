"""40-layer dev-only comparison with frozen dense protection and mixed hot PLE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

DENSE = [4 if i in (0,1,2,4,5,6,9,12,14,30,32) else 5 for i in range(40)]
DENSE_SHA = '46f16de3dd3dd8e0cc002feee53e9dfa98c411b3a459de8eb6520888b9c95156'
DP = '4d3a324008b3a82afc1cebe9c43059f6ca8c00e7245a436d202d4bcd2a077f53'
LEGACY = 'b3555401b6b01f61c1b826e1a761cda4ddf457d667ed4e2b83cf55e4a2ab622e'
PROTECTED = 'd417d27bf086a48e384d6bb2aa339b062bed1c42ca797832f31fc595ca3ec706'
CHANGED = {0,1,4,5,6,7,8,10,14,15,16,18,21,25,28,29,33,36,37,38}
OTHER = 14215570644-9906788578
HOT = '211bd227dec06d597a26a1f2842b8111b0c416a95c0888553c9fcebfa8625cb4'
TRAIN = 'a2dcbebb9823d4ad7cb4b2d6c2a836ee3b9415847034a4f5ab9d295f2d443620'
DEV = '3d67e110237436f921a39f135633c7bef7f2103ba4e55f165d3de3cfcc6c77ff'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path,digest):
    raw = path.read_bytes()
    if sha(raw)!=digest:
        raise ValueError(f'Unexpected SHA {path}: {sha(raw)}')
    return raw


def banks(mode,plan,summary,config,protected):
    source = json.loads(checked(summary/'dp_source_251666432.json',
        '626f67870ad9df789e351732603012fc9dbf47268759ee6b29111b4cb3737341'))
    recipes = json.loads(checked(config,'5054b8145eba51d5d29576d8b4aa72a3482524d2e5a5607267d23a813276cf92'))
    adaptive = json.loads(checked(summary/'dp_source_dp_adaptive.json',
        '054e49c5af957cca53f264fd4c7c50e7de175830faa7618fe44aadfc3080b52f'))
    paths = []
    sizes = {}
    for i in range(40):
        key = str(i)
        train = source[key]['train_sha']
        if recipes['dp6'][key]['train_sha']!=train:
            raise ValueError(key)
        new = protected and i in CHANGED
        src = adaptive[key] if new else source[key]
        if src['train_sha']!=train or src['dp6']!=sum(393216*q+49153 for q in plan[key] if q):
            raise ValueError(f'Source {i}')
        if mode=='dp6':
            continue
        path = Path(f'runs/a_protect30_{mode}_2001_L{i:02}.pt' if new else recipes[mode][key]['bank'])
        record = json.loads((summary/(path.stem+'.json')).read_bytes())
        checked(path,record['sha256'])
        bits = record['hybrid']['bits']
        if (record['train_sha']!=train or record['args']['seed']!=2001
            or record['args']['budget']!=src['budget']
            or sum(plan[key])-sum(bits)!=1 or record['resident_bytes']!=src['dp6']-3856
            or record['bits_sha256']!=sha(bytes(bits)) or len(bits)!=256
            or not all(a==b==0 or 2<=a<=b for a,b in zip(bits,plan[key],strict=True))):
            raise ValueError(f'Bank mismatch {path}')
        sizes[i] = record['resident_bytes']
        paths.append(f'{i}={path}')
    return paths,sizes


def run(args):
    import torch
    from tokenizers import Tokenizer
    from mosaic20.controls.route_cost import RouteCost
    from . import bench
    root = Path('E:/MosaicXIX')
    summary = Path('summaries')
    output = summary/(args.tag+'.jsonl')
    legacy = args.mode=='m8'
    dp = root/'summaries/dp_plan_m8.json' if legacy else summary/'dp6_251666432.json'
    protected = not args.uniform and not legacy
    if protected:
        dp = Path('mosaic20/d/dp6_protected.json')
    digest = LEGACY if legacy else PROTECTED if protected else DP
    plan = json.loads(checked(dp,digest))
    paths,sizes = ([],{}) if legacy else banks(args.mode,plan,summary,Path('mosaic20/teacher/depth30_dev.json'),protected)
    checked(Path('data/train.jsonl'),TRAIN)
    checked(Path('data/dev.jsonl'),DEV)
    tok = Tokenizer.from_file(str(root/'model/tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    docs = list(bench.docs(tok,Path('data'),'dev'))
    if len(docs)!=18 or {d['id'] for d,_ in docs}!=set(range(200048,200066)) or any(len(t)<256 for _,t in docs):
        raise ValueError('dev inputs')
    a = argparse.Namespace(root=root,tag=args.tag,scheme='uniform',quota=96,dp=dp,
        hybrid=paths,protect=None,cpu=False,hot3=False,mixed_hot=True,hot=65536,
        docs=18,contexts=[],mode=args.mode,protected=protected,dense_sha=DENSE_SHA)
    torch.manual_seed(19)
    start = time.monotonic()
    events = {}
    def emit(event,**values):
        events.setdefault(event,[]).append(values)
        row = dict(event=event,seconds=time.monotonic()-start,pid=os.getpid(),**values)
        line = json.dumps(row,default=str,allow_nan=False)
        print(line,file=log,flush=True)
        print(line[:200],flush=True)

    # DP path replaces 'selected'. Only the frozen dense vector is consumed.
    with output.open('x') as log,torch.inference_mode():
        emit('start',args=vars(a),seed=19,torch=torch.__version__,**bench.telemetry())
        with patch.object(bench,'choose',return_value=dict(dense=DENSE,selected=None)):
            m,head = bench.assemble(a,emit)
        p, = events['plan']
        loaded, = events['loaded']
        routed = loaded['routed']
        control = 10693859575 if legacy else 9906788578 if protected else 10064271654
        expected = sum(sizes.values()) if sizes else control
        if (p['dp_sha']!=digest or p['hot_sha']!=HOT or p['train_sha']!=TRAIN
            or p['exact_rows']!=65536 or sha(bytes(p['dense']))!=DENSE_SHA
            or loaded['weight_storage']!=loaded['cuda_weights'] or loaded['ple_cpu_mmap']
            or routed!=expected or loaded['cuda_weights']!=OTHER+routed
            or (not legacy and abs(routed-control)>53700198)
            or {r['i']:r['payload'] for r in events.get('hybrid',[])}!=sizes):
            raise ValueError('incompatible assembly')
        copies = events.get('hybrid',[])
        for r in copies:
            i = r['i']
            path = Path(paths[i].split('=',1)[1])
            ref = json.loads((summary/(path.stem+'.json')).read_bytes())
            if (r['bits_sha']!=ref['bits_sha256'] or r['sha256']!=ref['sha256']
                or r['correction_bytes']!=389360):
                raise ValueError(f'Checkpoint {i}')
        # Independent 512-byte rounding of routed allocations. CUDA allocator
        # overhead is measured separately by telemetry() after assembly.
        tensors = [t for layer in m.layers for t in layer.mlp.experts.state_dict().values()]
        if sum(t.nbytes for t in tensors)!=routed:
            raise ValueError('routed storage')
        fingerprint = [digest,DENSE_SHA,HOT,TRAIN,DEV,*[r['sha256'] for r in copies]]
        emit('assembly',recipe_sha=sha(''.join(fingerprint).encode()),
             runner_sha=sha(Path(__file__).read_bytes()),bench_sha=sha(Path(bench.__file__).read_bytes()),
             routed_rounded512=sum((t.nbytes+511)//512*512 for t in tensors))
        del tensors
        meter = RouteCost(m)
        with patch.object(bench.hf,'eager_attention_forward',bench.head_sliced):
            for d,t in docs:
                ids = torch.tensor([t[:256]],device='cuda')
                h = m(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
                if protected and args.mode=='dp6':
                    emit('mac_input',id=d['id'],token_sha256=sha(ids.cpu().int().numpy().tobytes()))
                    del h
                    continue
                emit('dev',id=d['id'],corpus='data',domain=d['domain'],group=d['group'],**bench.score(head,h,ids))
                del h
        mac = meter.finish()
        if mac['routed_bytes']!=routed or mac['tokens']!=4608 or mac['calls_per_layer']!=18 or len(mac['layers'])!=40:
            raise ValueError('RouteCost')
        emit('route_cost',**mac)
        emit('done',**bench.telemetry())


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['dp6','shared','private','frozen','owner','m8'])
    parser.add_argument('tag')
    parser.add_argument('--uniform',action='store_true')
    args = parser.parse_args()
    if not args.tag.isidentifier():
        parser.error('tag')
    run(args)
