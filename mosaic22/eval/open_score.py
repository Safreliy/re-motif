"""Reconcile Q-open pilot queue directories. Never output answers or token arrays.

Usage: python -B mosaic22/eval/open_score.py tokenizer.json open_dir manifest_1 pilot_dir_1 ...
Each pilot directory holds terminal.json and case-*.json. Omitted profiles are counted as missing.
"""
from pathlib import Path
import json
import math
import sys
import itertools
from statistics import mean
from prefixes import digest, tokenizer, tokhash
from score import grade, execute

ARMS=('dp6','shared2001')
CAPS={'sql':128,'python':64,'documents':64}
EOS={248046,248044}
PROTOCOL='6a3d99a3217f5e5334b75989a800219a7d523a102e1696143f91b7f6fe771a5d'
Q='94686110253c57dabc474d9c380b36747ee5229512c41eba9c206ec95cc2581e'


def check(cond,label):
    if not cond:
        raise ValueError(label)


def references(base, split="open"):
    check(split in ("open","sealed"),"split")
    lock=json.loads(Path(__file__).with_name('quality.lock.json').read_bytes())
    check(digest(Path(__file__).with_name('score.py').read_bytes())==lock['scorer_sha256'],'scorer lock')
    def read(name):
        raw=(base/name).read_bytes()
        check(digest(raw)==lock[split][name],split+' '+name)
        return list(map(json.loads,raw.splitlines()))
    refs={}
    for req,ref in zip(read('requests.jsonl'),read('labels.jsonl'),strict=True):
        name=req['case_id']
        check(name==ref['id'] and name.startswith(split+'-') and name not in refs,'open binding')
        check(tokhash(req['input_ids'])==req['input_sha256'],'locked prompt')
        if ref['domain']=='sql':
            table,=ref['tables']
            for db,v in zip(ref['fixtures'],ref['values'],strict=True):
                check(execute(base/db,[table],f'select * from {table} order by id')==
                      [[i,x] for i,x in enumerate(v,1)],'fixture rows')
            check(grade(ref,ref['reference'],base)['strict'],'canonical SQL')
        refs[name]=(req,ref)
    check(len(refs)==3*lock['n_per_domain'][split],'census')
    return refs


def evaluate(row,req,ref,tok,base,arm,*,mode="pilot"):
    name=req['case_id']
    domain=ref['domain']
    cap=CAPS[domain]
    check(row['case_id']==name and row['input_sha256']==req['input_sha256'],'binding')
    stop=row['stop']
    check(stop in ('eos','token_limit','timeout'),'terminal state')
    elapsed=max(row['wall_s'],row['elapsed_s'])
    check(0<elapsed<math.inf,'elapsed')
    record=dict(case_id=name,arm=arm,stop=stop,wall_s=row['wall_s'],elapsed_s=row['elapsed_s'],
                tokens=row['tokens'],completed=False)
    if stop=='timeout':
        return record
    expected={'pilot':'open_quality_generation','main':'confirmed_quality_generation'}
    check(row['case_mode']==mode and row['measurement']==expected[mode],'generation stage')
    check(row['model_arm']==arm and row['domain']==domain and row['max_new_tokens']==cap,'arm')
    check(row['input_token_match'] is True and elapsed<180,'deadline or input')
    out=row['output_ids']
    check(len(out)==row['tokens']==row['decoded_tokens']+1 and 0<len(out)<=cap,'generated length')
    check(row['output_token_sha256']==tokhash(out) and not EOS.intersection(out[:-1]),'output digest')
    if stop=='eos':
        check(row['terminal_eos_id']==out[-1] and out[-1] in EOS,'EOS')
        ids=out[:-1]
    else:
        check(len(out)==cap and out[-1] not in EOS and row['terminal_eos_id'] is None,'cap')
        ids=out
    text=tok.decode(ids,skip_special_tokens=False)
    check(text==row['text'],'decode')
    check(len(row['step_s'])==len(out)-1 and row['ttft_s']>0 and row['decode_s']>=0,'timing')
    check(math.isclose(row['ttft_s']+row['decode_s'],row['model_elapsed_s']),'duration')
    record.update(grade(ref,text,base), completed=True, empty=not text.strip(),
                  response_s=row['model_elapsed_s'],ttft_s=row['ttft_s'],
                  terminal_eos_id=row['terminal_eos_id'],output_token_sha256=tokhash(out))
    return record


def contrast(deltas):
    n=len(deltas)
    if not n:
        return None
    point=mean(deltas)
    if n<3:
        return dict(delta=point,ci95=None)
    # Exact empirical resampling within this one domain of three families.
    samples=sorted(mean(x) for x in itertools.product(deltas,repeat=n))
    def quantile(p):
        loc=(len(samples)-1)*p
        i=int(loc)
        return samples[i]+(loc-i)*(samples[i+1]-samples[i])
    return dict(delta=point,ci95=[quantile(.025),quantile(.975)])


def summarize(refs, rows):
    domains={}
    for domain in CAPS:
        names=[key for key,(_,ref) in refs.items() if ref['domain']==domain]
        check(len(names)==3,'domain count')
        block={}
        for arm in ARMS:
            found=[rows[(arm,key)] for key in names if (arm,key) in rows]
            completed=[r for r in found if r['completed']]
            block[arm]=dict(planned=len(names),missing=[key for key in names if (arm,key) not in rows],
                finished=len(completed),timeouts=sum(r['stop']=='timeout' for r in found),
                eos=sum(r['stop']=='eos' for r in completed),token_limit=sum(r['stop']=='token_limit' for r in completed),
                empty=sum(r['empty'] for r in completed),completed_tokens=sum(r['tokens'] for r in completed),
                success_per_planned=sum(r['strict'] for r in completed)/len(names),
                scores_on_finished={k:sum(r[k] for r in completed) for k in ('strict','format','extracted')},
                time_to_strict_s=[r['response_s'] for r in completed if r['strict']])
        pairs=[key for key in names if all(rows.get((a,key),{}).get('completed') for a in ARMS)]
        block['paired_finished']=pairs
        block['shared_minus_dp6']={metric:contrast([int(rows[ARMS[1],key][metric])-int(rows[ARMS[0],key][metric])
                                                   for key in pairs]) for metric in ('strict','format','extracted')}
        domains[domain]=block
    return domains


def run(tokenizer_path,base,*inputs):
    check(len(inputs)%2==0 and inputs,'manifest and directory pairs required')
    refs=references(base)
    tok=tokenizer(tokenizer_path)
    rows,packages={},{}
    for manifest,folder in zip(inputs[::2],inputs[1::2],strict=True):
        raw=manifest.read_bytes()
        plan=json.loads(raw)
        t=(folder/'terminal.json').read_bytes()
        end=json.loads(t)
        check(plan['stage']==end['stage']=='pilot' and end['plan_sha256']==digest(raw),'pilot plan')
        check(plan['protocol_sha256']==PROTOCOL and plan['timeout_s']==180 and Q in plan['command'],'protocol')
        check(plan['profile_sha256']==end['profile_sha256'] and plan['package_id']==end['package_id'],'profile')
        name=plan['package_id']
        check(name not in packages and len(plan['tasks'])==3,'duplicate or incomplete plan')
        tasks=plan['tasks']
        arm,domain=tasks[0]['model_arm'],tasks[0]['domain']
        check(arm in ARMS and domain in CAPS and plan['required_tokens']==CAPS[domain],'cap')
        check([c['case_id'] for c in tasks]==[n for n,(_,ref) in refs.items() if ref['domain']==domain],'order')
        files=sorted(folder.glob('case-*.json'))
        check(len(files)<=3 and end['missing']==[t['case_id'] for t in tasks[len(files):]],'missing')
        timeouts=[]
        for i,(path,h) in enumerate(zip(files,end['receipts'],strict=True)):
            data=path.read_bytes()
            c=json.loads(data)
            task=tasks[i]
            key=task['case_id']
            check(path.name==f'case-{i:05d}.json' and h==digest(data) and c['plan_sha256']==digest(raw),'receipt')
            req,ref=refs[key]
            check(task['open'] and task['mode']=='pilot' and task['model_arm']==arm and task['domain']==domain,'task')
            check(task['input_ids']==req['input_ids'] and 'answer_token_ids' not in task,'generation isolation')
            check((arm,key) not in rows,'duplicate pair')
            record=evaluate(c['row'],req,ref,tok,base,arm)
            if record['stop']=='timeout':
                timeouts.append(key)
            rows[arm,key]=dict(record,receipt_sha256=h)
        check(timeouts==end['timeouts'],'timeouts')
        packages[name]=dict(plan=digest(raw),terminal=digest(t),status=end['status'])
    return dict(packages=packages,rows=list(rows.values()),domains=summarize(refs,rows),
                scope='Open only. Content is graded on the locked extracted answer. Descriptive paired intervals within domain.')


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
