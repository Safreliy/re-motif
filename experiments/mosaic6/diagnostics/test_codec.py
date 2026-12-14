import unittest
import numpy as np
from .codec import encode, decode, memory, browser


class TestCodec(unittest.TestCase):
    def setUp(self):
        self.data = dict(tasks={'z':dict(map=[4,2]), 'a':dict(map=[4])},
                         defs=[dict(kind='kernel')], config=dict(group=4),
                         state={'bank':np.arange(18,dtype='<f4').reshape(3,6)[:,::2],
                                'p.num_batches_tracked':np.array(9123,dtype='<i8'),
                                'heads.z.weight': np.array([-0.,1.,-30.],dtype='<f4')})

    def test_exact(self):
        blob = encode(self.data)
        p = decode(blob)
        self.assertEqual(list(p['tasks']), ['z','a'])
        for k,v in p['state'].items():
            a = self.data['state'][k]
            self.assertEqual((a.shape,a.dtype,a.tobytes()),(v.shape,v.dtype,v.tobytes()))
        self.assertEqual(encode(p),blob)
        m = memory(blob)
        self.assertEqual((m['shared'],m['bn_buffers'],m['task_heads'],m['addresses']), (36,8,12,3))
        self.assertEqual(len(browser(blob)['state']), 2)

    def test_versions(self):
        self.data['versions'] = {'z':dict(mode='filters',state={'bank':self.data['state']['bank']+1})}
        blob = encode(self.data)
        self.assertEqual(blob,encode(decode(blob)))
        self.assertEqual(memory(blob)['versions'],36)
        self.assertNotEqual(browser(blob,'z')['state']['bank'],browser(blob,'a')['state']['bank'])

    def test_mutate(self):
        blob = encode(self.data)
        for bad in (blob[1:], blob[:-1], blob+b'garbage', blob[:16]+bytes(10)+blob[26:]):
            with self.assertRaises(ValueError):
                decode(bad)
        for value in (np.array(float('nan')), np.array([{}]), np.zeros(600000,'<f4')):
            self.data['state']['bank'] = value
            with self.assertRaises(ValueError):
                encode(self.data)
