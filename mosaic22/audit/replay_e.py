"""E-LOCAL-01 accounting. Recompute from the queue receipt, not the summary."""
from itertools import product
from statistics import mean
from math import isclose, isfinite
from pathlib import Path
import json
import sys
from check_s import require,sha

H=2048
W=512
PER_BLOCK=32
BLOCKS=H*W//PER_BLOCK
BASIS=12*BLOCKS*18
EDGE_MAC=3*H
REPAIR=30*EDGE_MAC*4+32*(4+2+1)
PROMOTED=REPAIR//4
ARMS={'q4_0_selected','q4_0_private','q4_0_shared','q4_0_pruning_control',
      'mixed_q4_q5_equal_bytes','fp8_selected','dp6_network'}

def accounting():
    return dict(per_layer=dict(
        codec_payload_q4_0=BASIS,repair_values=30*EDGE_MAC*4,coef_indices_masks=32*(4+2+1),
        repair_total=REPAIR,equal_q5_0_blocks=PROMOTED,
        mixed_payload=BASIS+4*PROMOTED,repaired_payload=BASIS+REPAIR,
        one_expanded_basis_fp32=12*H*W*4,
        three_expanded_bases_and_both_repairs_fp32_in_worker=3*12*H*W*4+2*REPAIR,
        bytes_in_complete_model_file=None,
        added_projection_mac_per_four_distinct_routes=dict(
            shared_nonzero=32*EDGE_MAC,private_nonzero=30*EDGE_MAC,
            shared_executed=32*EDGE_MAC,private_executed=32*EDGE_MAC)),
        notes=['Payload includes the Q4_0 and Q5_0 scales. Equality excludes common descriptors and file packaging.',
               'Expanded tensor bytes are derived. Worker also retains DP6, activations, optimizer temporaries and allocator buffers.',
               'MAC counts matrix projections only. Private computes eight channels on every route, then masks one on each of the last two experts.'])

def paired(values,base):
    delta=[(x-y)/63 for x,y in zip(values,base,strict=True)]
    boot=sorted(mean(sample) for sample in product(delta,repeat=3))
    return dict(delta_nats_per_token=mean(delta),source_deltas=delta,
                descriptive_exact_percentile95_linear=[.35*boot[0]+.65*boot[1],.35*boot[-1]+.65*boot[-2]],
                descriptive_exact_percentile95_nearest_rank=[boot[0],boot[-1]])

def layer(r):
    ids=r['experts']
    require(len(set(ids))==4 and set(map(str,ids))==set(r['weights']), 'experts')
    require(r['designed_pruning']==[ids[-1]],'pruning')
    require(r['repair_bytes']==dict(shared=REPAIR,private=REPAIR),'bytes')
    require(r['repair_mac_per_active_expert']==8*EDGE_MAC,'MAC')
    require(r['bank_active_edge_slots']==dict(shared=32,private=30),'active edges')
    require(all(v in (16,32,64) for v in r['selected_steps'].values()),'schedule')
    promoted=0
    for e in ids:
        matrices=r['weights'][str(e)]
        require([m['role'] for m in matrices]==['gate','up','down'],'roles')
        for m in matrices:
            require(m['shape']==([H,W] if m['role']=='down' else [W,H]),'dimensions')
            require(m['qtype']=='Q4_0' and m['codec_bytes']==18*BLOCKS,'Q4_0')
            n=m['equal_q5_0_blocks']
            require(0<=n<=BLOCKS and m['equal_codec_bytes']==18*BLOCKS+4*n,'Q5_0')
            promoted+=n
    require(promoted==PROMOTED,'equal payload')
    nmse=r['eval_weighted_nmse']
    require(bool(sum(r['eval_routed']))==(nmse is not None),'coverage')
    fractions={}
    if nmse:
        require(all(0<=x and isfinite(x) for x in nmse.values()),'NMSE')
        for a in ('shared','private','equal_bytes','q4_0_pruned'):
            fractions[a]=1-nmse[a]/nmse['q4_0'] if nmse['q4_0']>0 else None
            if a in ('shared','private') and fractions[a] is not None:
                require(isclose(fractions[a],r['eval_'+a+'_recovered_fraction'],abs_tol=1e-12),'recovery')
    return dict(layer=r['layer'],evaluation_hits=r['eval_routed'],recovered=fractions)

def replay(case,pilot):
    require(sha(pilot)=='8d72ec1ffaa7c091341a918363cbd9694a088c716f778cebbb47116c02f18792','pilot')
    r=json.loads(case)['row']
    require(r['stop']=='fixed' and r['tokens']==189 and r['token_match'] is True,'completion')
    require(r['input_sha256']==sha(pilot)==r['token_sha256'],'plan')
    expected=json.loads(pilot)['dataset']['evaluation_token_sha256']
    require([expected[k] for k in ('P04','P05','P06')]==r['evaluation_token_sha256']==r['bound_token_sha256'][-3:],'inputs')
    require(len(r['bound_token_sha256'])==12 and sha(''.join(r['bound_token_sha256']).encode())==r['output_token_sha256'],'binding')
    require(r['codec_fixture_hex']=={'Q4_0':'003c'+'80'*16,'Q5_0':'003c0000ffff'+'00'*16},'codec')
    require([x['layer'] for x in r['local']]==[0,20,39],'layers')
    require(set(r['network'])==ARMS and set(r['network_route_coverage'])==ARMS-{'dp6_network'},'arms')
    require(r['restored_frozen_tensor_count']>0,'restoration')
    losses={}
    for arm,values in r['network'].items():
        require(len(values)==3 and all(x['tokens']==63 and isfinite(x['nll_sum']) for x in values),'63 targets')
        losses[arm]=[x['nll_sum'] for x in values]
    mac={}
    for key,widths in [('shared',[8]*4),('private',[8,8,7,7])]:
        cover=r['network_route_coverage']['q4_0_'+key]
        require(set(cover)=={'0','20','39'} and all(len(x)==3 for x in cover.values()),'route census')
        counts=[x['selected_expert_hits'] for rows in cover.values() for x in rows]
        mac[key]=dict(selected_hits=sum(map(sum,counts)),executed=8*EDGE_MAC*sum(map(sum,counts)),
                      active=EDGE_MAC*sum(n*k for row in counts for n,k in zip(row,widths,strict=True)))
    return dict(receipt_sha256=sha(case),accounting=accounting(),local=[layer(x) for x in r['local']],
                paired_vs_q4_0={k:paired(x,losses['q4_0_selected']) for k,x in losses.items()},
                shared_vs_equal_bytes=paired(losses['q4_0_shared'],losses['mixed_q4_q5_equal_bytes']),
                shared_vs_private=paired(losses['q4_0_shared'],losses['q4_0_private']),repair_mac_across_eval=mac,
                limitation='Open n=3. Exact 27 bootstrap resamples are descriptive only. No raw activations to recompute NMSE.')

def verify(directory,pilot):
    def read(name):
        return (directory/name).read_bytes()
    terminal=read('terminal.json')
    require(sha(terminal)=='723208007d5203cc101f69a7f4f0b5896ac3d6c1bfd412c6b5070e9bf7a66888','terminal')
    t=json.loads(terminal)
    case=read('case-00000.json')
    require(t['status']=='complete' and not t['missing'] and not t['timeouts'] and t['receipts']==[sha(case)],'completion')
    plan=read('manifest-bounded.json')
    require(t['plan_sha256']==sha(plan)==json.loads(case)['plan_sha256'],'plan')
    profile=read('profile.json')
    require(sha(profile)==t['profile_sha256']==json.loads(plan)['profile_sha256'],'profile')
    require(json.loads(profile)['pilot_sha256']==sha(pilot),'protocol')
    require(json.loads(profile)['smoke_evidence_sha256']==sha((directory.parent/'S-open-v3/summary.json').read_bytes()),'S')
    result=replay(case,pilot)
    result['mean_nll_nats_per_token']={k:sum(r['nll_sum'] for r in v)/189
                                      for k,v in json.loads(case)['row']['network'].items()}
    return result

if __name__=='__main__':
    result=accounting() if len(sys.argv)==1 else verify(Path(sys.argv[1]),Path(sys.argv[2]).read_bytes())
    print(json.dumps(result,indent=2,allow_nan=False))
