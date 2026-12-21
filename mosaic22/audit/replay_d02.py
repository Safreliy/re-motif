"""Reconcile P01 diagnostics from 8a91fdd. No GPU execution or timing claim."""
import json
from pathlib import Path
import sys
from check_s import require, sha
from replay_a import token_sha

P01='a6b30ce62c117858f56813f38c051aafda3dc27b11eac2bc6ab30b59aaf5654d'
COUNTS=dict(conv=30,keys=10,values=10,recurrent=30,linear_length=30,layer_length=40,
            qsa_complete_pools=10,qsa_masked_pools=10,qsa_raw_tail=10,ple_conv=1,ple_tokens=1)


def load(root,name,case,terminal,plan):
    folder=root/name/'bounded'
    raw=(folder/'case-00000.json').read_bytes()
    end=(folder/'terminal.json').read_bytes()
    require(sha(raw)==case and sha(end)==terminal,'case or terminal')
    c,t=json.loads(raw),json.loads(end)
    require(t['status']=='complete' and not t['timeouts'] and not t['missing']
            and t['receipts']==[case] and t['plan_sha256']==c['plan_sha256']==plan,'link')
    row=c['row']
    require(row['input_sha256']==P01 and row['stop']=='fixed','input')
    return row


def drift(a):
    ref=a['baseline_output']
    require(ref==a['baseline_repeat_ids']==a['frozen_output'] and len(ref)==9
            and token_sha(ref)==a['output_token_sha256'],'baseline')
    alt=a['suffix_output']
    require(alt==a['suffix_historical_output']==ref[:8]+[353] and ref[8]==49265
            and a['token_match'] is False,'first mismatch')
    require(a['suffix_proposal_lengths']==[2,2,2,2,1] and
            a['suffix_accepted_lengths']==a['suffix_historical_accepted_lengths']==[0,0,2,0,0],'acceptance')
    for key,v in a['forced_arms'].items():
        logits=v['fixed_id_logits']
        require(v['candidate_cache_length']==264 and v['argmax_id']==
                max([353,49265],key=lambda t:logits[str(t)]),'argmax')
        diff=v['first_route_id_difference']
        print(key,logits,v['argmax_id'],diff and diff['layer'])
    start,_,_,last=a['suffix_calls']
    require(start['reported_output_position']==5 and start['prediction']['argmax_id']==ref[5]
            and last['reported_output_position']==8 and last['input_ids']==[ref[7]]
            and last['prediction']['argmax_id']==alt[8] and last['entry_length']==263,'suffix')
    print('suffix at 8',last['prediction']['fixed_id_logits'])


def fields(obj):
    f=obj['by_field']
    require({k:v['fields'] for k,v in f.items()}==COUNTS and
            all(not (v['nonfinite'] or v['schema_mismatch']) for v in f.values()),'schema')
    return f


def crop(b):
    require(b['forwards']==31 and b['diagnostic_only'] and not b['eos_tested'],'scope')
    ids=[]
    for retained,sc in enumerate(b['scenarios'],1):
        ref=sc['b1_output_ids']
        require(sc['retained']==retained and len(sc['arms'])==2 and len(ref)==5,'scenarios')
        require(sc['arms'][0]['suffix']!=sc['arms'][1]['suffix'],'suffix pair')
        for index,arm in enumerate(sc['arms']):
            require(arm['prefill_id']==ref[0]==17 and arm['forced_reject_by_block']
                    and arm['retained_prediction_ids'][-1]==ref[1]!=arm['suffix'][0],'boundary')
            same=fields(arm['same_block_crop'])
            require(all(v['exact']==v['fields'] and v['max_abs_delta']==0 for v in same.values()),'crop')
            prior=fields(arm['same_block_before_crop_vs_b1'])
            require(prior['recurrent']['max_abs_delta']>0 and prior['ple_conv']['max_abs_delta']>0,'pre-crop')
            require([s['teacher_input_id'] for s in arm['steps']]==[None]+ref[1:-1],'teacher inputs')
            for j,s in enumerate(arm['steps']):
                diff=s['logits_versus_b1']
                require(diff['observed_id']==diff['reference_id']==ref[j+1] and not diff['bytes_equal'],'ID')
                ids.append(diff['observed_id'])
                f=fields(s['versus_b1'])
                for key in ('layer_length','linear_length','ple_tokens'):
                    require(f[key]['exact']==COUNTS[key],key)
                for key in ('keys','values','recurrent','conv','ple_conv'):
                    require(f[key]['exact']==0 and f[key]['max_abs_delta']>0,key)
                require(f['qsa_complete_pools']['exact']==(10 if j+retained<4 else 0),'QSA')
                if index:
                    state=s['versus_suffix_a']
                    require(state['field_count']==182 and state['visible_exact'] and
                            [x['field'] for x in state['mismatches']]==['qsa_masked_pools']*(10 if j==0 else 0)
                            and s['logits_versus_suffix_a']['bytes_equal'],'suffix vs suffix')
            print('retained',retained,'arm',index,'max logits delta',
                  max(s['logits_versus_b1']['max_abs_delta'] for s in arm['steps']))
    require([17]*4+ids==b['diagnostic_ids'] and len(ids)==16 and
            token_sha(b['diagnostic_ids'])==b['output_token_sha256'],'diagnostic IDs')


if __name__=='__main__':
    root=Path(sys.argv[1])
    drift(load(root,'P01-IDX8-DRIFT-02','51ca57b499df3683b7b998865dba1e4f12c149efe0c762e1643c1eeeee7fd320',
               '15a1500002f3567ae2a8f24b9dbd62ea0df6c2c4b3649baa8d8eea0383ed8a74',
               '2539a6e71bdb998441c19cfddd30f695f16d3158468fe1234da3de3f77d0b4ac'))
    crop(load(root,'D02-CROP-ISOLATION-01','e56b2f44b98e0ac06b7b3c4f138b81f5a60a814fd733dc1d4298576c0e738ac5',
              '856218dc878a1253b2b74fe85fe8c910406b67859f5a3e699f7feb5ee99d5a24',
              'a681964dbab8271633a03a691ebe68222e0e404c377cb21c02f3ccf5fa3e232b'))
