"""Recompute the cost of verification conditional on perfect proposals at P02."""
import sys
import json
from pathlib import Path
from check_s import require,sha
from replay_a import token_sha

PLAN='66ce374f07ed776b3d67d693b4548bbe8ac735aec1505c9fd0824ee5631f4364'
TERMINAL='37eca761575fe9aaf94edb55fdafbab5ecfcf2b841be2ef533ba01ff1a6ce6ee'


def replay(folder):
    raw = (folder/'plans/manifest-bounded.json').read_bytes()
    end = (folder/'bounded/terminal.json').read_bytes()
    require(sha(raw)==PLAN and sha(end)==TERMINAL, 'seal')
    p,t = json.loads(raw),json.loads(end)
    require(t['plan_sha256']==PLAN and t['status']=='complete' and not t['missing'] and not t['timeouts'],'terminal')
    require([task['k'] for task in p['tasks']]==[1,2,3,4,8],'k order')
    outputs = set()
    rows = []
    for i,(task,h) in enumerate(zip(p['tasks'],t['receipts'],strict=True)):
        case = (folder/'bounded'/f'case-{i:05d}.json').read_bytes()
        evidence = json.loads(case)
        require(sha(case)==h and evidence['plan_sha256']==PLAN,'case digest')
        r = evidence['row']
        a = r['reference']
        require(r['case_id']==task['case_id'] and r['input_sha256']==task['input_sha256'],'input')
        require(r['oracle_verification_only'] and r['token_match'] and r['output_ids']==a['output_ids'],'parity')
        require(r['stop']==a['stop']=='fixed' and r['decoded_tokens']==a['decoded_tokens']==16,'length')
        require(len(a['output_ids'])==17 and token_sha(a['output_ids'])==r['output_token_sha256'],'output')
        outputs.add(r['output_token_sha256'])
        k = task['k']
        remaining = 16
        expected = []
        while remaining>1:
            block = min(k,remaining-1)
            expected.append(block)
            remaining -= block+1
        require(r['proposal_lengths']==r['accepted_lengths']==expected,'accepted prefix')
        require(r['accepted']==r['proposed']==sum(expected) and r['rollback_s']==0,'totals')
        require(len(r['iterator_s'])+r['accepted']==16 and len(a['iterator_s'])==16,'iterations')
        base, cost = a['decode_s'], r['decode_s']
        require(0<=cost-r['fork_s']-r['verify_s']-r['draft_s']<0.05,'timing consistency')
        rows.append(dict(k=k, lengths=expected, iterations=len(r['iterator_s']), reference_tps=16/base,
                         ideal_verification_tps=16/cost,verify_s=r['verify_s'],fork_s=r['fork_s'],
                         measured_pair_wall_s=r['wall_s'],both_decodes_tps=16/(base+cost),
                         extra_s_at_break_even=base-cost,extra_s_at_ten_percent=base/1.1-cost,
                         extra_s_at_ten_tps=16/10-cost))
    require(len(outputs)==1,'cross-k reference')
    return dict(plan=PLAN,terminal=TERMINAL,output=outputs.pop(),rows=rows,ci95=None,
                scope='One open prefix. Oracle reads prior outputs. Extra time assumes unchanged block sizes and full acceptance.')


if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
