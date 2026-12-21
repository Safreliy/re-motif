"""Recompute the L0 grouped BF16 numerical screen from preserved open receipts."""
import json
import math
from pathlib import Path
import sys
from check_s import require,sha


def audit(folder,protocol):
    raw = protocol.read_bytes()
    require(sha(raw)=='cf6196217830b4be7a1258a0810e55ef90859e84281978817a2f850af01e08d7','rules')
    spec = json.loads(raw)
    plan = (folder/'plans/manifest-bounded.json').read_bytes()
    raw_case = (folder/'bounded/case-00000.json').read_bytes()
    end = (folder/'bounded/terminal.json').read_bytes()
    require(sha(end)=='b634b33d8ce8df5cc5af9ca889385a294454e3c75d817d232dd56ca38757c67f','terminal')
    t,c,p = map(json.loads,(end,raw_case,plan))
    require(t['plan_sha256']==c['plan_sha256']==sha(plan) and sha(raw) in p['command'],'plan')
    require(t['receipts']==[sha(raw_case)] and not t['timeouts'] and not t['missing'],'case')
    row = c['row']
    task, = p['tasks']
    require(row['input_sha256']==task['input_sha256'] and row['case_id']==task['case_id'],'binding')
    require(row['input_token_sha256']==[s['token_sha256_64'] for s in spec['sources']],'prompts')
    require(row['tokens']==256 and row['input_token_match'] and p['stage']=='bounded','counts')
    floor = spec['memory_budget']
    require(row['gpu_free_before_bytes']>=floor['prelaunch_min_free_cuda_bytes'] and
            row['host_before']['host_available_physical_bytes']>=floor['prelaunch_min_free_host_bytes'],'memory')
    weights = floor['routed_fp8_bytes']+floor['routed_scale_bytes']
    dense = row['logical_layer_bytes']-floor['routed_decoded_bytes']
    require(row['host_staged_bytes']==row['h2d_bytes']==weights+dense+256*2048*2,'transfer')
    require(row['single_load_s']==4*row['load_s_per_input'] and row['single_load_s']>=
            sum(row[key] for key in ('host_materialize_s','h2d_s','fp8_decode_and_place_s')),'load')
    rules = spec['verification']
    ids = [s['id'] for s in spec['sources']]
    hashes = row['output_hidden_sha256']
    repeat = {}
    for branch in ('b1','b4'):
        a,b = hashes[branch]
        require(set(a)==set(b)==set(ids) and all(len(bytes.fromhex(x))==32
                for d in (a,b) for x in d.values()),'output hashes')
        repeat[branch] = (a==b)
    require(row['repeat_b1_exact']==repeat['b1'],'B1 repeat')
    rms,peak = [],[]
    passed = 0
    for i,group in enumerate(row['numerical_pairs']):
        for name,pair in zip(ids,group,strict=True):
            count = pair['entries']
            require(count==64*2048*4 and 0<=pair['exact_entries']<=count,'shape')
            require((pair['exact_entries']==count)==(hashes['b1'][i][name]==hashes['b4'][i][name]),'equality')
            rms.append(pair['normalized_rms'])
            peak.append(pair['max_abs_delta_over_reference_rms'])
            require(pair['finite'] and all(0<=v<math.inf for v in (rms[-1],peak[-1])),'finite')
            valid = (rms[-1]<=rules['normalized_rms_limit'] and
                     peak[-1]<=rules['per_input_max_delta_limit_in_reference_rms_units'])
            require(valid==pair['pass'],'per-input decision')
            passed += valid
    require(passed==row['comparisons_passed'] and len(peak)==row['comparisons_required']==8,'decision')
    require(not row['numerical_pass'] and passed==0 and row['stop']=='numerical_mismatch'
            and t['status']=='stopped','refusal')
    return dict(case_sha256=sha(raw_case),repeat_hashes_equal=repeat,passed=passed,
                normalized_rms=[min(rms),max(rms)],peak_in_rms=[min(peak),max(peak)],
                staged_bytes=row['h2d_bytes'],load_per_input_s=row['load_s_per_input'],
                eligible=False,scope='Layer zero. Independent check uses saved summaries, no hidden tensor values.')


if __name__=='__main__':
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
