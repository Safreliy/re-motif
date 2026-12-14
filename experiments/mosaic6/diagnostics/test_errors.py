import base64
import hashlib
import unittest
import numpy as np
from .errors import decode, summarize, compare, truth, transfer_pairs


class TestErrors(unittest.TestCase):
    def test_loss_and_gain(self):
        a = dict(seed=2,k=20,task='c12',phase='test',steps=[0,1],support_sha='x',name='a')
        b = dict(a,name='b',pos=3)
        y = truth(a)
        u = np.stack([y,y]).astype('uint8')
        v = u.copy()
        u[:,0:2] = 1
        v[1,1:4] = 2
        pred = {}
        for r,p in ((a,u),(b,v)):
            r['predictions'] = {'c12':hashlib.sha256(p.tobytes()).hexdigest()}
            r['accuracy'] = (p==y).mean(1)*100
            pred[r['name']] = decode(r,base64.b64encode(p.tobytes()))
        with self.assertRaises(ValueError):
            decode(a,base64.b64encode(v.tobytes()))
        summary = summarize([a,b],pred)
        self.assertEqual(summary['c12']['adapt'][0],[195,2,3,0,0])
        d = compare(transfer_pairs([a],[b]),pred)['all']
        self.assertEqual(d['probe']['gained'],2)
        self.assertEqual(d['adapt'],dict(lost=2,gained=1,base_correct=498,changed_wrong=1,n=500))
        with self.assertRaises(ValueError):
            compare([(a,dict(b,seed=3))], pred)
