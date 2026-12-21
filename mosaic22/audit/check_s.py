"""Reconcile immutable protocol, public regression, fresh files, and frozen model metadata."""
import json, sys, hashlib, zipfile
from pathlib import Path
from collections import Counter

def sha(b):
    return hashlib.sha256(b).hexdigest()

def require(test, label):
    if not test:
        raise ValueError(label)

def audit(root, results):
    p=(root/'protocol.json').read_bytes()
    require(sha(p)=='6a3d99a3217f5e5334b75989a800219a7d523a102e1696143f91b7f6fe771a5d','protocol')
    for f,h in json.loads(p)['inputs']['archive_sha256'].items():
        require(sha((Path('context/files')/f).read_bytes())==h,f)
    xx=zipfile.ZipFile('context/files/xx-source-b476b238.zip')
    xxi=zipfile.ZipFile('context/files/mosaic21-6123731f.zip')
    binding=json.loads(xxi.read('mosaic21/runner/open-binding.json'))
    for arm,spec in binding['profiles'].items():
        require(sha(xx.read(spec['recipe']))==spec['sha256'],arm)
        rows=[json.loads(s) for s in xxi.read(f'mosaic21/results/run01-cuda-smoke/{arm}.jsonl').splitlines()]
        obs=[r['actual'] for r in rows if r['event']=='smoke_row']
        require(len(obs)==30 and sum(len(r.get('logits',[]))==4 for r in obs)==12,arm)
        require(sum(r.get('targets')==255 for r in obs)==18,arm)
        print(arm,'reference observations',len(obs))
    old={r['path']:r for r in map(json.loads,xxi.read('mosaic21/ops/gpu-file-hashes.jsonl').splitlines())}
    for r in json.loads(xxi.read('mosaic21/ops/run01-launch.json'))['files']:
        old[r['path']]=dict(actual=r['sha256'],expected=r['sha256'],bytes=r['bytes'])
    seen={}
    for group,n in [('small',64),('weights',73)]:
        buf=(results/f'GPU-INV-{group}.json').read_bytes()
        rows=[r for b in json.loads(buf)['batches'] for r in b['files']]
        require(len(rows)==n or group=='small' and len(rows)>n,group)
        for r in rows:
            path=r['path']
            require(path not in seen and r['sha256']==r['expected_sha256']==old[path]['actual']==old[path]['expected'] and old[path]['bytes'] in (None,r['bytes']),path)
            seen[path]=r['sha256']
        print(group,sha(buf),Counter(r['role'] for r in rows))
    for f in ['dev','tasks_dev']:
        require(seen[f'E:/MosaicXX/data/{f}.jsonl']==binding[f+'_sha256'],f)
    for layer in json.loads(xx.read(binding['profiles']['shared2001']['recipe']))['layers']:
        require(seen['E:/MosaicXX/'+layer['path']]==layer['sha256'],layer['path'])
    require(seen['E:/MosaicXIX/model/tokenizer.json']==binding['tokenizer_sha256'],'tokenizer')
    for f in ('runtime','worker','smoke'):
        print(f,sha((root/'model'/f'{f}.py').read_bytes()))
    print('XX inputs pending before import at runtime',len(binding['xx_inputs'].keys()-{k.removeprefix('E:/MosaicXX/') for k in seen}))

if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
