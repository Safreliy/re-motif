import unittest
from .resources import mosaic, cnn, plain, chain_cost, amortize


class TestResources(unittest.TestCase):
    def test_counts(self):
        cfg = dict(width=64,group=4,pool=2,levels=6,inner='identity')
        d = mosaic(cfg,5)
        self.assertEqual(d['mac'], 256*12*64+768*(27*64*4+64**2)+1280)
        self.assertEqual(d['one_task'], 16*4*36+12*64+7*128+6*4096+1285)
        cfg['inner']='untied'
        self.assertEqual(mosaic(cfg,5)['bank'], 3*6*16*4*4*9)
        self.assertEqual(mosaic(cfg,5)['mac'], d['mac'])
        for mode,depth in [('plain',1), ('deep',3)]:
            sep = plain(dict(cfg,inner=mode),5)
            self.assertEqual(sep['mac'], 256*12*64+768*(depth*9*64+64**2)+1280)
            self.assertEqual(sep['shared'],d['shared']-d['bank']+6*depth*9*64)
        cfg['inner']='silu'
        self.assertEqual(mosaic(cfg,5)['inner_scalars'], 2*768*64)
        self.assertEqual(cnn(10)['mac'], 9*(3*32*1024+32*64*256+64*96*64)+3840)

    def test_charges(self):
        orders = [['a','b'], ['b','a']]
        resets = [dict(seed=1,task=t,bytes=100+i,times=[.25,1+i],seconds=2.2)
                  for i,t in enumerate(orders[0])]
        cumulative = [dict(resets[orders[0].index(t)], order=o, pos=i+1)
                      for o,seq in enumerate(orders) for i,t in enumerate(seq)]
        r = chain_cost(resets,orders,reset=True)
        c = chain_cost(cumulative,orders)
        self.assertEqual(r['storage'],201.)
        self.assertEqual(c['storage'],100.5)
        self.assertEqual(r['physical'],2)
        self.assertEqual(r['logical'],4)
        self.assertEqual(amortize(r,12,n=2),7.5)
        self.assertEqual(r['fit_s'],c['fit_s'])
        for bad in (cumulative[:-1], cumulative*2):
            with self.assertRaises(ValueError):
                chain_cost(bad,orders)
