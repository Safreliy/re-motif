import base64
from copy import deepcopy
import unittest
import numpy as np

from .lineage import inspect_chain


def archive():
    defs=[dict(kind='kernel',born='source') for _ in range(16)]
    defs+=[dict(kind='P',left=i,right=(i+5)%16,born='source') for i in range(16)]
    defs+=[dict(kind='Q',left=i+16,right=(3*i+1)%16,born='source') for i in range(16)]
    routes=list(range(32,48))*6
    m=dict(tasks={'source':dict(map=routes)},state={'heads.source.weight':'a','heads.source.bias':'b'},
           config={},seed=0,defs=defs,sha256='test')
    models=[]
    for i,task in enumerate(('c12','c13','c14')):
        routes=routes.copy()
        if i!=1:
            parent=32 if i==0 else 48
            routes[64]=routes[80]=len(defs)
            defs.append(dict(kind='Q',left=16,right=i+2,born=task,parent=parent))
        m['tasks'][task]=dict(map=routes)
        for field in ('weight','bias'):
            m['state']['heads.'+task+'.'+field]=task
        raw=np.full(2304,i,dtype='<f4').tobytes()
        m['state']['bank']=base64.b64encode(raw).decode()
        models.append(dict(model=deepcopy(m),task=task,position=i+1))
    return models


class TestLineage(unittest.TestCase):
    def test_retention(self):
        items=archive()
        inspect_chain(items)
        self.assertEqual(items[1]['lineage']['drift'],1.)
        self.assertEqual(items[1]['lineage']['inherited'],2)
        self.assertEqual(items[2]['lineage']['birth'],49)
        self.assertEqual(items[2]['lineage']['changed'],2304)
        items[1]['model']['state']['heads.c12.weight']='different'
        with self.assertRaisesRegex(ValueError,'old head'):
            inspect_chain(items)
        items=archive()
        items[2]['model']['defs'][49]['left']=19
        with self.assertRaisesRegex(ValueError,'mutation'):
            inspect_chain(items)
        items=archive()
        items[2]['model']['tasks']['c14']['map'][64]=48
        with self.assertRaisesRegex(ValueError,'places'):
            inspect_chain(items)
