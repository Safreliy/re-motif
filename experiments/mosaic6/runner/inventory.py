"""Offline checks on compact archives. Reconstruct score identities without PyTorch."""
import base64, gzip, hashlib, json, sys
from collections import defaultdict
from pathlib import Path

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read(path):
    with (gzip.open(path,'rb') if path.suffix=='.gz' else path.open('rb')) as f:
        return json.load(f)

def rows(path):
    with gzip.open(path) as f:
        for line in f:
            yield line.rstrip(b'\n')

def check_block(root,name,proof):
    logits=list(rows(root/(name+'scores.jsonl.gz')))
    originals=list(rows(root/(name+'.rows.jsonl.gz')))
    classifications=list(rows(root/(name+'classes.jsonl.gz')))
    assert len(originals)==len(logits)==len(classifications)>0
    assert len(proof)==3*len(logits)
    out=[]
    for raw,score,pred in zip(originals,logits,classifications):
        record=json.loads(raw)
        result=json.loads(score)
        key,labels=json.loads(pred)
        assert key==record['name']==result['name']
        assert result['json_sha']==digest(raw)
        assert result['accuracy']==record['accuracy'] and record['matrix']==result['matrix']
        assert digest(base64.b64decode(labels,validate=True))==result['predictions'][result['task']]
        assert proof[key+'.json']==[len(raw),digest(raw)]
        assert proof[key+'.pt']==[result['bytes'],result['pt_sha']]
        assert result['bytes']<=2**21 and proof[key+'.npz'][1]==result['npz_sha']
        assert digest((root/(key+'.pt')).read_bytes())==result['pt_sha'] if (root/(key+'.pt')).exists() else True
        out.append(result)
    return out

def verify_budget(root,names):
    lock=read(root/'lock.json')
    by_group=defaultdict(list)
    states={}
    model_bytes=0
    artifact_bytes=defaultdict(int)
    artifact_counts=defaultdict(int)
    for name in names:
        receipt=read(root/(name+'.done'))
        assert receipt['code']==0 and receipt['sha256']==lock['plans'][receipt['plan']]
        proof=read(root/(name+'.artifacts.json.gz'))
        if (root/(name+'scores.jsonl.gz')).exists():
            batch=check_block(root,name,proof)
            for r in batch:
                states[r['name']]=r['pt_sha']
                by_group[(r['method'],r['inner'],r['k'])].append(r)
        for path,(size,h) in proof.items():
            artifact_bytes[Path(path).suffix]+=size
            artifact_counts[Path(path).suffix]+=1
            if path.endswith('.pt'):
                model_bytes+=size
                states[path[:-3]]=h
            candidate=root/path
            if candidate.exists():
                assert candidate.stat().st_size==size and digest(candidate.read_bytes())==h,path
    summaries=[]
    for (method,inner,k),runs in sorted(by_group.items()):
        for r in runs:
            if r['parent']:
                assert states[r['parent']]==r['parent_sha'],r['name']
        reset=[r for r in runs if r['mode']=='reset']
        cum=[r for r in runs if r['mode']=='cum']
        checked_t1=0
        avoided_wall=0.
        saved=0.
        repeated=0
        if method in ('growth','plain','nogrowth','fixed'):
            by_key={(r['seed'],r['task']):r for r in reset}
            assert len(by_key)==len(reset)
            for t in cum:
                pair=by_key[t['seed'],t['task']]
                for key in ('batch_sha','aug_sha','head_sha','support_sha'):
                    assert t[key]==pair[key],(t['name'],key)
                if t['pos']==1:
                    for key in ('parent_sha','proposals_sha','accuracy','pt_sha','npz_sha'):
                        assert t[key]==pair[key],(t['name'],key)
                    checked_t1+=1
                if t['order']==3:
                    source=t['name'].split('/')[0]
                    assert pair['name']==lock['reset_links'][source][inner+'/'+t['task']]
            for r in reset:
                copies=sum(t['task']==r['task'] and t['seed']==r['seed'] for t in cum)
                if copies:
                    saved+=(copies-1)*r['times'][-1]
                    avoided_wall+=(copies-1)*r['seconds']
                    repeated+=copies-1
        summaries.append(dict(method=method,inner=inner,k=k,unique=len(runs),
                              reset=len(reset),cum=len(cum),reused=repeated,avoided_fit_s=saved,
                              identical_t1=checked_t1,avoided_row_s=avoided_wall,
                              fit_s=sum(r['times'][-1] for r in runs),
                              row_s=sum(r['seconds'] for r in runs),
                              max_pt=max(r['bytes'] for r in runs)))
    return dict(plans=len(names),stored_pt_bytes=model_bytes,artifact_bytes=artifact_bytes,
                artifact_counts=artifact_counts,groups=summaries)

if __name__=='__main__':
    root=Path(sys.argv[1])
    names=[Path(k).stem for k in read(root/'lock.json')['plans']
           if (root/k).with_suffix('.artifacts.json.gz').exists()]
    print(json.dumps(verify_budget(root,names),indent=1))
