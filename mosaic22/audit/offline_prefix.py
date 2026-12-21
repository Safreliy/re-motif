"""Audit predeclared prefix scores and cost units from open P01/P02 only."""
from pathlib import Path
import json
import sys
import math
from collections import Counter
from check_s import require,sha
from replay_a import token_sha


def read(path,h):
    data=path.read_bytes()
    require(sha(data)==h,'SHA '+str(path))
    return json.loads(data)


def suffix(history,n):
    # Enumerate candidate endings in forward order. Maximize length, then recency.
    matches=[(size,end) for end in range(1,len(history))
             for size in range(1,min(8,end)+1) if history[end-size:end]==history[-size:]]
    if not matches:
        return []
    _,end=max(matches)
    return history[end:end+n]


def audit(root,inputs,lock,report):
    h='2193a73a35a24d83bd04d3fc353c10ba4f5e4b6259fea7b6b1e600f23df68c04'
    hashes=read(lock,h)['inputs']
    out=read(report,'52965242040ce3ca993d3a766deadd64efc4b1be2a28c64a369b25f047f56363')
    require(out['lock_sha256']==h and out['matched_independent_sources']==1,'scope')
    refs={}
    for arm in ('shared','no_bank','suffix','oracle'):
        source='P02' if arm=='oracle' else 'P01'
        prefix=read(inputs/(source+'.json'),hashes['sources'][source])['ids'][:256]
        path=root/('C-ORACLE-01' if arm=='oracle' else f'D-DEV-01-{arm}-256-k2')
        name={'oracle':'p02_reference','suffix':'suffix_timing'}.get(arm,arm)
        r=read(next(path.rglob('case-00000.json')),hashes[name])['row']
        b=r['reference']
        ids=refs.setdefault(source,b['output_ids'])
        require(b['output_ids']==ids and b['stop']=='fixed' and r['input_sha256']==token_sha(prefix)
                and len(ids)==(17 if arm=='oracle' else 9),'B1 histories')
        learned=arm in ('shared','no_bank')
        if learned:
            require(r['output_ids']==ids and r['output_token_sha256']==token_sha(ids)
                    and r['accepted_lengths']==[0]*7 and r['proposal_lengths']==[2]*6+[1]
                    and len(r['iterator_s'])==8 and r['proposed']==13 and r['accepted']==0
                    and r['rollback_s']>0,'one anchor replay')
        block=out['p02_suffix'] if arm=='oracle' else out['p01'][arm]
        for width,label in ((2,'full_k2'),(1,'clipped_k1')):
            observed=block[label]
            matches=[]
            for pos in range(1,len(ids)-1):
                if min(2,len(ids)-1-pos)!=width:
                    continue
                proposal=[] if learned else suffix(prefix+ids[:pos],width)
                correct=0
                for candidate,target in zip(proposal,ids[pos:]):
                    if candidate!=target:
                        break
                    correct+=1
                matches.append(dict(next_output_index=pos,max_k=width,
                                    offered=width if learned else len(proposal),match_length=correct))
            lengths=[m['match_length'] for m in matches]
            require(matches==observed['per_step'] and observed['decision_count']==len(matches)
                    and observed['first_token_matches']==sum(x>0 for x in lengths)
                    and observed['offered_decisions']==sum(m['offered']>0 for m in matches)
                    and observed['prefix_match_length_histogram']==dict(Counter(map(str,lengths)))
                    and observed['mean_match_length_per_decision']==sum(lengths)/len(lengths),'prefix census')
            print(arm,label,lengths)
        if arm!='oracle':
            factor=1.1*(len(ids)-1)/b['decode_s']/len(r['iterator_s'])
            needed=factor*r['decode_s']-1
            require(math.isclose(needed,out['cost'][name]['needed_accepted_per_iteration_for_10_percent']),'cost')
            print(arm,'required mean',needed)
            if arm=='shared':
                phase=sum(r[k] for k in ('draft_s','verify_s','fork_s'))
                require(math.isclose(factor*phase-1,out['shared_cost_without_rollback']
                                     ['needed_accepted_per_iteration_for_10_percent']),'optimistic cost')
                print('remove rollback only',factor*(r['decode_s']-r['rollback_s'])-1,
                      'remove rollback and overhead',factor*phase-1)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
