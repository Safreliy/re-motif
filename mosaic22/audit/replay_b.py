"""Replay B-FUSED-01 against both P02 references and the separate P02 oracle run."""
import json
import math
import sys
from pathlib import Path
import numpy as np
from check_s import require, sha
from replay_a import token_sha

PLAN = 'ad3c9ac013e7924c21eab282ef0a4e4bd0386c8c43aba596da71c3a5c4116c33'
ORACLE_OUTPUT = '06f3f3b1b9fcc756770d38f7278e1a24167349c27105e2de828feb62ab3516a4'


def pair_stats(values):
    return np.quantile(values,[.50,.95],method='linear').tolist()


def replay(folder):
    # The full manifest carries prefix IDs. Re-check the approved digest from
    # the operator build and the exact schedule audited before launch.
    end = (folder/'bounded/terminal.json').read_bytes()
    t = json.loads(end)
    build = (folder/'build.json').read_bytes()
    require(sha(build)=='0d2d75ce744d1fc5b09ca0188b1d82e6321f28011394373ab5d5d8701f19179d','build')
    require(sha(end)=='ab7d089cb7dd6027fa5dc508c752e3ec829d5713c50e39c85842f29913524919','terminal')
    require(json.loads(build)['manifest-bounded.json']['sha256']==t['plan_sha256']==PLAN,'seal')
    require(sha((folder/'profile.json').read_bytes())==t['profile_sha256'],'profile')
    require(t['status']=='complete' and not t['missing'] and not t['timeouts'],'terminal')
    require(t['require_match'] and t['required_tokens']==17,'matching')
    tasks = [dict(case_id='B-fused-P02-k2-bounded/'+str(i+1),candidate_first=bool(i),
                  input_sha256='fb12afe3523f4d1c0a81dd5dd9debaa358b7285dd4bcbb50dd502f29e232164e',
                  timeout_s=85) for i in range(2)]
    logs, chronology = [], []
    for i,(task,h) in enumerate(zip(tasks,t['receipts'],strict=True)):
        case = (folder/'bounded'/f'case-{i:05d}.json').read_bytes()
        evidence = json.loads(case)
        require(sha(case)==h and evidence['plan_sha256']==PLAN,'case digest')
        b = evidence['row']
        a = b['reference']
        require(b['case_id']==task['case_id'] and b['arm']=='fused','case')
        require(task['input_sha256']==b['input_sha256']==b['token_sha256'],'input')
        require(b['token_match'] and b['output_ids']==a['output_ids'] and len(b['output_ids'])==17,'parity')
        require(token_sha(b['output_ids'])==b['output_token_sha256']==ORACLE_OUTPUT,'independent P02 output')
        for label,row in ([('target',a),('fused',b)][::-1] if task['candidate_first'] else [('target',a),('fused',b)]):
            require(row['decoded_tokens']==16 and row['proposed']==0 and row['stop']=='fixed','step count')
            require(len(row['step_s'])==16 and row['step_s']==row['iterator_s'],'timing format')
            require(all(0<x<math.inf for x in [*row['step_s'],row['ttft_s'],row['decode_s']]),'timing')
            require(row['verify_s']<=sum(row['step_s'])<=row['decode_s'] and row['decode_s']+row['ttft_s']<=task['timeout_s'],'time census')
            chronology.append((label,row))
        logs.append(math.log(a['decode_s']/b['decode_s']))
    timings = {}
    for branch in ('target','fused'):
        rows = [r for label,r in chronology if label==branch]
        timings[branch] = dict(tps=[16/r['decode_s'] for r in rows],
            step_s_p50_p95=pair_stats([x for r in rows for x in r['step_s']]),
            ttft_s_p50_p95=pair_stats([r['ttft_s'] for r in rows]),
            peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in rows))
    return dict(plan=PLAN,terminal=sha(end),receipts=t['receipts'],output=ORACLE_OUTPUT,
                order=[label for label,_ in chronology],timings=timings,
                ttft_ratio_p50_p95=[b/a for a,b in zip(*(v['ttft_s_p50_p95'] for v in timings.values()))],
                ratios=[math.exp(x) for x in logs],lift=math.expm1(sum(logs)/2),
                independent_sources=1,ci95=None,eos_tested=False,scope='B-FUSED-01 P02 diagnostic only')


if __name__=='__main__':
    print(json.dumps(replay(Path(sys.argv[1])),indent=2))
