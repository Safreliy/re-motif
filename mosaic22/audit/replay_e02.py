"""Audit E-02 open receipts against family fixtures, layout and checkpoint rules."""
import json, math, sys
from pathlib import Path
from check_s import sha, require
from e02 import check_layout, REPAIRS, mac
from replay_a import token_sha

ARMS = ['dp6','fp8_layer','q4_0_layer','shared','private','pruned','mixed_equal']
TRAIN = json.loads(Path(__file__).with_name('e02-train.json').read_bytes())


def check_preparation(prep, task):
    check_layout(prep)
    require(prep['validated_matrices']==768,'shape census')
    require(prep['train_token_sha256']==TRAIN,'training hashes')
    hashes = TRAIN + prep['validation_token_sha256'] + [task['input_sha256']]
    require(len(set(hashes))==len(hashes)==16, 'split')
    corrections = {}
    for arm in ('shared','private'):
        log = prep[arm]
        scores = log['validation']
        require(log['updates']==64 and [s['step'] for s in scores]==[16,32,64], 'update budget')
        require(all(0<=s['validation_weighted_residual']<math.inf for s in scores),'validation')
        best = min(scores,key=lambda s:(s['validation_weighted_residual'],s['step']))
        require(best['step']==log['selected_step'],'checkpoint rule')
        tensors = log['repair_tensors']
        require(len(tensors)==6,'buffer count')
        for field,rows,cols,size in REPAIRS:
            buf = tensors[field]
            require(buf['shape']==[rows,cols] and buf['bytes']==rows*cols*size,'buffer geometry')
            require(buf['dtype']=={1:'torch.uint8',2:'torch.int16',4:'torch.float32'}[size], 'buffer dtype')
            require(len(bytes.fromhex(buf['sha256']))==32, 'tensor digest')
        require(log['actual_mac_per_route']==49152 and log['useful_mac_per_channel']==6144, 'MAC')
        require(log['active_edge_slots']==log['active_expert_rows']*(8 if arm=='shared' else 1),'links')
        if arm=='private':
            require(log['active_unique_channels']==log['active_expert_rows']==30,'private')
        corrections[arm] = {key:t['sha256'] for key,t in tensors.items()}
    if not task['pilot_cap']:
        require(task['repair_tensor_hashes']==corrections, 'fixed training outputs')
        require(all(task[k]==prep[k] for k in ['train_token_sha256','validation_token_sha256']), 'prior')


def fingerprint(prep):
    record = dict(train=prep['train_token_sha256'],validation=prep['validation_token_sha256'],
                  repairs={arm:prep[arm]['repair_tensors'] for arm in ('shared','private')},
                  codec=prep['codec_data_sha256'],serialization=prep['serialization'])
    return sha(json.dumps(record,sort_keys=True,allow_nan=False).encode())


def audit(root, sources, stage):
    folder = root/stage
    plan = (root/'plans'/f'manifest-{stage}.json').read_bytes()
    p = json.loads(plan)
    t = json.loads((folder/'terminal.json').read_bytes())
    require(t['plan_sha256']==sha(plan) and t['status']=='complete' and not t['timeouts'] and not t['missing'],'terminal')
    require(p['profile_sha256']==t['profile_sha256'] and p['require_match'],'profile')
    require(p['stage']==stage and len(p['tasks'])=={'short':1,'pilot':3}[stage],'stage')
    require(p['protocol_sha256']==t['protocol_sha256']=='62c61a061530fb3ac28d6c77d63f8c47e5f98d6f56e3a82bd6bf1344327b9aeb','protocol')
    require(p['profile_sha256']==sha((root/'plans/profile.json').read_bytes()),'binding')
    require(p['proof_sha256']==sha((root/'plans/proof.json').read_bytes()),'proof')
    require(p['timeout_s']==180 and p['series_s']==900 and p['startup_s']==300 and p['required_tokens']==63,'budgets')
    startup = json.loads((folder/'worker.json').read_bytes())['startup_wall_s']
    require(0<startup<=p['startup_s'],'startup')
    if stage=='pilot':
        previous = root.with_name(root.name.removesuffix('-pilot')+'-short')
        require(sha((previous/'short/terminal.json').read_bytes())==p['prior']['sha256'],'prior terminal')
        short = audit(previous,sources,'short')
        require(short['preparation_sha256']==p['preparation_sha256'] and
                short['profile_sha256']==p['profile_sha256'],'prior profile')
    results = []
    for i,(task,h) in enumerate(zip(p['tasks'],t['receipts'],strict=True)):
        raw = (folder/f'case-{i:05d}.json').read_bytes()
        c = json.loads(raw)
        r = c['row']
        require(sha(raw)==h and c['plan_sha256']==sha(plan),'receipt')
        require(task['open'] and task['family']==f'V{i+1:02d}' and r['case_id']==task['case_id'],'fixture')
        ids = json.loads((sources/(task['family']+'.json')).read_bytes())['ids'][:task['context']]
        require(token_sha(ids)==task['input_sha256']==r['token_sha256']==r['input_sha256'],'input')
        require(r['token_match'] and token_sha(ids[1:])==r['output_token_sha256'],'targets')
        require(r['tokens']==len(ids)-1==(7 if stage=='short' else 63),'targets count')
        require(r['stop']==('pilot_cap' if stage=='short' else 'fixed'),'stop')
        check_preparation(r['preparation'],task)
        identity = fingerprint(r['preparation'])
        require(stage=='short' or identity==p['preparation_sha256'],'codec and repairs')
        require(r['preparation']['layer']==r['layer']==int(p['command'][p['command'].index('--layer')+1]),'layer')
        order = ARMS[i:]+ARMS[:i]
        require(r['arm_order']==(order[::-1] if i%2 else order),'order')
        require(set(r['scores'])==set(ARMS) and all(v['tokens']==r['tokens'] for v in r['scores'].values()),'arms')
        nll = {a:v['nll_sum']/r['tokens'] for a,v in r['scores'].items()}
        require(all(0<=s<math.inf for s in nll.values()), 'score')
        require(len(r['activation_sha256'])==3 and all(len(bytes.fromhex(s))==32 for s in r['activation_sha256']),'trace')
        require(set(r['nmse'])==set(ARMS[1:]) and r['nmse']['fp8_layer']==0,'teacher')
        results.append(dict(id=task['family'],case_sha256=h,wall_s=r['wall_s'],guard_s=max(r['wall_s'],r['elapsed_s']),nll=nll,
            delta_shared_q4=nll['shared']-nll['q4_0_layer'],delta_shared_mixed=nll['shared']-nll['mixed_equal'],
            mac=mac(r['routing_coverage'],len(ids)),nmse=r['nmse']))
    seconds = (9 if stage=='short' else 1.25)*max(row['guard_s'] for row in results)
    require(seconds<p['timeout_s'] and seconds*p['planned_tasks']+startup<p['series_s'],'ETA')
    return dict(plan_sha256=sha(plan),cases=results,ci95=None,guard_estimate_s=seconds,
                terminal_sha256=sha((folder/'terminal.json').read_bytes()),startup_s=startup,
                preparation_sha256=identity,profile_sha256=p['profile_sha256'],
                timeout_s=p['timeout_s'],scope='Open diagnosis only, no held-out families.')


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]),indent=2))
