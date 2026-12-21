"""Reconcile open B short ABBA blocks, including the first divergence. No held-out inputs."""
import json
import sys
from pathlib import Path
from statistics import geometric_mean
from check_s import require, sha
from replay_a import token_sha

# Preflight v2 manifests. Input IDs stay in the operator's scratch.
SEALS = {
    'fixed-256': ('c42ea9e8444e6e0d1d583b5615bb0ab58f48622b26f2a318ec74ff1ca137e3a4',
                  'a6b30ce62c117858f56813f38c051aafda3dc27b11eac2bc6ab30b59aaf5654d'),
    'fixed-2048': ('8e328805cd320bc65ede832a9699d215f6e96682115c844c6db0c71bb93ab8c8',
                   '78813b4e33912bb58af16facb47884df327dee5384be8344c7667800b1d5dcc6'),
    'fixed-8192': ('43f71c52efbb91b6745a7fcdae0ba966c3c5e6bc93ea4d713d051117f8d2f429',
                   '0555ec9423e112649e842cb075e61905555aede192a04c15aa8ff095f926435c'),
    'eos': ('7108d65a078837edcbbe5f232418f3e0c50d32821e3be8295300249bb712be4c',
            '046724b98b81a8936bcf178cc191ed103e6e6f3406d4dc0fcc60b80117c9b15f')
}
ORDER = ['target','fused','fused','target']
EOS = {248046,248044}


def block(folder, name):
    manifest, prompt = SEALS[name]
    terminal = (folder/'terminal.json').read_bytes()
    end = json.loads(terminal)
    raw = (folder/'case-00000.json').read_bytes()
    case = json.loads(raw)
    require(manifest == end['plan_sha256'] == case['plan_sha256'], 'manifest')
    require(end['receipts']==[sha(raw)] and end['stage']=='short' and end['require_match'],'receipt')
    row = case['row']
    real = name=='eos'
    require(row['input_sha256']==prompt and row['stage']=='short','input')
    require(row['source']==('open-python-01' if real else 'P01'),'source')
    if not real:
        require(row['context_tokens']==int(name.split('-')[1]),'context')
    require([w['arm'] for w in row['warmups']]==['fused','target'],'warmup order')
    arms = row['observed_arms']
    require(2<=len(arms)<=4 and [a['arm'] for a in arms]==ORDER[:len(arms)],'measured order')
    first = arms[0]['output_ids']
    diff = None
    speeds = []
    for i, arm in enumerate(arms):
        ids = arm['output_ids']
        require(token_sha(ids)==arm['output_token_sha256'],'output digest')
        require(arm['tokens']==len(ids)==1+arm['decoded_tokens']==1+len(arm['step_s']),'token accounting')
        if real:
            require(1<=len(ids)<=8 and arm['stop']=='eos' and ids[-1]==arm['terminal_eos_id']
                    and ids[-1] in EOS and not EOS.intersection(ids[:-1]),'observed EOS')
        else:
            require(len(ids)==17 and arm['stop']=='fixed' and arm['terminal_eos_id'] is None,'fixed')
        require(0<arm['ttft_s']<=arm['wall_s'] and 0<arm['decode_s']<=arm['wall_s'],'timing')
        speeds.append((len(ids)-1)/arm['decode_s'])
        if ids!=first:
            require(i==len(arms)-1,'continued after divergence')
            pos = next((j for j,(a,b) in enumerate(zip(first,ids)) if a!=b),min(len(first),len(ids)))
            mismatch = row['mismatch']
            require(mismatch['position']==pos and mismatch['earlier_ids_from_position']==first[pos:pos+2]
                    and mismatch['this_ids_from_position']==ids[pos:pos+2],'reported difference')
            diff = dict(index_zero_based=pos,expected=first[pos:pos+1],observed=ids[pos:pos+1],run=i+1)
    exact = diff is None and len(arms)==4
    require(row['token_match'] is exact and row['observed_real_eos'] is (real and exact),'parity')
    require(row['stop']==('mismatch' if diff else 'eos' if real else 'pilot_cap'),'status')
    require(diff is None or end['status']=='stopped','failure must stop this profile')
    relative = None
    if exact and not real:
        relative = geometric_mean([speeds[1]/speeds[0],speeds[2]/speeds[3]])-1
    return dict(case_sha256=sha(raw),terminal_sha256=sha(terminal),terminal_status=end['status'],
                reason=end.get('reason'),observed_runs=len(arms),missing_runs=4-len(arms),
                tokens_per_run=len(first),parity=exact,first_divergence=diff,real_eos=real and exact,
                observed_tps=speeds,ttft_s=[a['ttft_s'] for a in arms],short_decode_relative=relative,ci95=None)


if __name__=='__main__':
    data = {}
    paths = [Path(p) for p in sys.argv[1:]]
    for path in paths:
        name, = [k for k in SEALS if json.loads((path/'terminal.json').read_bytes())['plan_sha256']==SEALS[k][0]]
        require(name not in data,'duplicate receipt')
        data[name] = block(path,name)
    require(data.keys()==SEALS.keys(),'need all four short profiles')
    print(json.dumps({k:data[k] for k in SEALS},indent=2,allow_nan=False))
