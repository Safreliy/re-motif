"""Recompute both J30 rejection scenarios from the two actual continuations."""
from pathlib import Path
import json
import sys
from check_s import sha, require
from replay_a import token_sha


def replay(folder):
    build = (folder/'build.json').read_bytes()
    require(sha(build)=='b89354a8d99795dd648ed981f471609a3b27e08118b3d1be26d0271c82dc9b4f','seal')
    end = (folder/'bounded/terminal.json').read_bytes()
    require(sha(end)=='bd473c874d9015a5126b165fae47e357f2081fa6658e26998694cb834be1f690','terminal')
    t = json.loads(end)
    case = (folder/'bounded/case-00000.json').read_bytes()
    c = json.loads(case)
    require(t['status']=='complete' and t['receipts']==[sha(case)],'receipt')
    require(t['plan_sha256']==c['plan_sha256']==json.loads(build)['manifest-bounded.json']['sha256'],'plan')
    require(t['profile_sha256']==sha((folder/'profile.json').read_bytes()),'profile')
    r = c['row']
    require(r['arm']=='native_boundary' and r['boundary_diagnostic_only'] and not r['real_eos_verified'],'scope')
    require(r['input_sha256']==r['token_sha256']=='a6b30ce62c117858f56813f38c051aafda3dc27b11eac2bc6ab30b59aaf5654d','P01')
    require(r['token_match'] and r['tokens']==9 and r['stop']=='fixed','scenario count')
    ref = r['reference']['output_ids']
    require(token_sha(ref)=='d519ec7a0dd9b0d8aa5fd8ce3b60a9fb476d41a1d5ed250c71ec3dabaae5f7df','P01 baseline')
    rows, combined = [], []
    for i,scenario in zip(range(2),r['boundary_checks'],strict=True):
        require(scenario['forced_rejection_after']==i and scenario['candidate_rejected_id']!=ref[i+1],'forced refusal')
        native = scenario['native_boundary_predictions']+scenario['matching_continuation']
        clean = scenario['reference_boundary_predictions']+scenario['clean_continuation']
        require(native==clean==ref[1:i+5] and scenario['token_match'],'post-rejection sequence')
        expected = token_sha(native)
        require(expected==r['native_scenario_output_token_sha256'][i]==r['reference_scenario_output_token_sha256'][i],'scenario')
        combined.extend(native)
        fields = scenario['cache_fields']
        for name,count in [('ple_tokens',1),('cumulative_length_linear',30)]:
            require(fields[name]['exact_tensor_count']==fields[name]['tensor_count']==count,'discrete state')
        delta = {key:v['max_abs_float_delta'] for key,v in fields.items() if v['exact_tensor_count']<v['tensor_count']}
        require(len(scenario['logit_linf'])==3 and scenario['ple_token_cache_observed'],'continuation')
        rows.append(dict(rejected_after=i,matched_ids=len(native),state_max_abs=delta,
                         max_logit_delta=max(scenario['logit_linf'])))
    require(combined==r['diagnostic_reference_ids']==r['output_ids'],'combined')
    require(token_sha(combined)==r['output_token_sha256']==r['reference_output_token_sha256'],'digest')
    return dict(case=sha(case),rows=rows,eos_tested=False,cache_exact=not any(s['state_max_abs'] for s in rows),
                scope='Block forward plus crop compared with incremental replay. Does not isolate crop.')


if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
