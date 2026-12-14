import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .audit import check_files, check_part
from .collect import artifact
from .errors import truth


class TestAggregate(unittest.TestCase):
    def synthetic(self, root):
        tasks = [f'c{t}' for t in range(12,20)]
        sequences = [tasks,tasks[::-1],tasks[2:]+tasks[:2]]
        (root/'ms00').mkdir()
        name='m20s00'
        idx=0
        with gzip.open(root/(name+'classes.jsonl.gz'),'wt') as classes, \
                gzip.open(root/(name+'scores.jsonl.gz'),'wt') as scores:
            for inner in ('silu','identity'):
                source='ms00/'+inner+'0'
                record=dict(name=source,seed=0,pt_sha='0',steps=2000,batch=256,
                            config=dict(inner=inner),fit_s=32.,bytes=1024,peak=1.)
                (root/(source+'.json')).write_text(json.dumps(record))
                for order in range(-1,3):
                    reset=order<0
                    parent=source
                    for pos,task in enumerate(sequences[order]+['c10all'],1):
                        r=dict(seed=0,order=order,task=task,phase='test',name=f'{name}/{idx:05}',
                               k=20,inner=inner,method='growth',mode='reset' if reset else 'cum',
                               pos=1 if reset else pos,parent=source if reset else parent,parent_sha='0',
                               pt_sha='0',times=[1.,3.],accuracy=[100.,100.],support_sha='1',
                               steps=[0,120],probe=40,batch=64,bytes=1024,seconds=4.)
                        y=truth(r)
                        encoded=np.stack([y,y]).astype('uint8').tobytes()
                        r['predictions']={task:hashlib.sha256(encoded).hexdigest()}
                        print(json.dumps(r),file=scores)
                        print(json.dumps([r['name'],base64.b64encode(encoded).decode()]),file=classes)
                        idx+=1
                        parent=r['name']
        output={}
        for key,ext in [('c100',False),('c10all',True)]:
            effects={}
            for arch in ('L','N'):
                for stage in ('transfer_','transfer_probe_'):
                    effects[stage+arch]=dict(mean=0,by_task={
                        task:dict(n_orders=sum(task in s[1:] for s in sequences),mean=0) for task in tasks})
            methods={m:dict(probe=100.,adapt=100.,curve=[dict(seconds=3)],
                            bytes_position=[1024] if ext else [
                                1024*(i if m.endswith('R') else 1) for i in range(1,9)])
                     for m in ('LC','LR','NC','NR')}
            output[key]={'20':dict(orders=[0,1,2],seeds=[0],sequences=sequences,
                                   methods=methods,effects=effects)}
        return output

    def test_recount(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            summary=self.synthetic(root)
            data=artifact(root,'main',20,1)
            self.assertEqual(len(check_files([data],root)),4)
            p=check_part(data,summary,'main',20,1)
            self.assertEqual(p['c100']['switches']['N']['all']['probe']['n'],10500)
            self.assertEqual(p['c10all']['switches']['L']['all']['adapt']['n'],30000)
            p['c100']['confusion']['NC']['c12']['adapt'][0][0]-=1
            with self.assertRaisesRegex(ValueError,'confusion counts'):
                check_part(data,summary,'main',20,1)
            (root/'ms00/silu0.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'file digest'):
                check_files([data],root)

    def test_paired_k(self):
        from .audit import check_paired_k
        seeds=list(range(32))
        orders=[0,1,2]
        inputs={f'm{k}s{s:02}{kind}.jsonl.gz':'a'*64 for k in (20,100) for s in seeds
                for kind in ('scores','classes')}
        def block(v):
            return dict(mean=v,by_seed=[v]*32,by_order=[v]*3,by_position=[None]+[v]*7,
                        by_order_position=[[None]+[v]*7 for i in orders])
        sample=dict(post_hoc=True,seeds=seeds,orders=orders,positions=list(range(2,9)),
                    paired_cells=672,nested_supports=256,paired_jobs=2048,inputs_sha256=inputs,
                    effects=dict(k20=block(-.5),k100=block(-.1),delta=block(.4)))
        ext={'c100':{k:dict(pooled=dict(seeds=seeds,orders=orders,effects=dict(
              transfer=dict(mean=sample['effects']['k'+k]['mean'])))) for k in ('20','100')}}
        check_paired_k(sample,ext,inputs)
        sample['effects']['delta']['by_seed'][:2]=[.5,.3]
        with self.assertRaisesRegex(ValueError,'difference by_seed'):
            check_paired_k(sample,ext,inputs)
