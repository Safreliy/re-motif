import unittest
import numpy as np

from .analysis import primary
from .telemetry import usage
from .latency import plan_from, profile


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.pred={}
        self.audit=dict(phase='hold',k=20,method='growth',orders=[0,1],
                        sequences=[['c10','c11'],['c11','c10']],seeds=[0],
                        methods={},effects={})
        for inner,label in [('identity','L'),('silu','N')]:
            self.audit['effects']['transfer_'+label]=dict(mean=-2)
            self.audit['effects']['transfer_probe_'+label]=dict(mean=0)
            for order in (-1,0,1):
                reset = order<0
                m = label+('R' if reset else 'C')
                self.audit['methods'][m] = dict(probe=100,adapt=100 if reset else 99,
                    curve=[dict(seconds=3)],bytes_position=[100,200 if reset else 100])
                for i,task in enumerate(self.audit['sequences'][max(order,0)]):
                    name = 'example/'+str(len(self.rows))
                    self.rows.append(dict(phase='hold',inner=inner,task=task,order=order,
                        seed=0,k=20,method='growth',mode='reset' if reset else 'cum',
                        name=name,pos=1 if reset else i+1,bytes=100,seconds=4,batch=64,
                        times=[1.,2.,3.],probe=40,steps=[0,60,120],support_sha='sample',
                        accuracy=[100,100,98 if i and not reset else 100]))
                    pred = np.stack([np.repeat(np.arange(5),150)]*2)
                    if i and not reset:
                        pred[-1,:15]=1
                    self.pred[name] = pred

    def test_match(self):
        d=primary(self.rows,self.pred,self.audit)
        self.assertEqual(d['costs']['NC']['position'][1]['cumulative_s'],6)
        self.assertEqual(d['switches']['N']['all']['adapt']['lost'],30)
        self.assertEqual(d['confusion']['LR']['c10']['probe'][0][0],150)
        self.pred[self.rows[-1]['name']][-1,0]=0
        with self.assertRaisesRegex(ValueError,'transfer_N'):
            primary(self.rows,self.pred,self.audit)

    def test_monitor(self):
        points = [[100+4*i,10*i,100,110,62] for i in range(6)]
        ledger = [dict(plan='a',start=98,end=110,code=0),
                  dict(plan='b',start=115,end=126,code=1)]
        report = usage(points,ledger)
        self.assertEqual(report['worker_wall_s'],15)
        self.assertEqual(report['during_plans']['samples'],5)
        self.assertEqual(report['all']['mean_gpu_pct'],25)
        self.assertEqual(report['failures'][0]['plan'],'b')
        with self.assertRaises(ValueError):
            usage(points[::-1],ledger)
        with self.assertRaises(ValueError):
            usage(points,ledger*2)

    def test_timing_order(self):
        selected=plan_from(self.rows,task='c10')
        self.assertEqual(len(selected['jobs']),2)
        self.assertTrue(all(self.rows[int(j['name'].split('/')[1])]['mode']=='reset'
                            for j in selected['jobs']))
        calls=[]
        methods={k:lambda b,k=k:calls.append((k,b)) for k in ('a','b','c')}
        rows=profile(methods,{1:1,64:64},2,3,lambda:None)
        for b in (1,64):
            order=[k for k,t in calls if t==b][6::6]
            self.assertEqual(''.join(order),'abcbcacab')
            for label,timing in rows[str(b)].items():
                self.assertEqual(len(timing['samples_ms']),3)
                self.assertAlmostEqual(timing['images_s']*timing['ms'],b*1000)


    def test_energy(self):
        from .telemetry import reconcile
        points = [[100+4*i,10*i,100,110,62] for i in range(6)]
        ledger = [dict(plan='a',start=98,end=110,code=0),
                  dict(plan='b',start=115,end=126,code=1)]
        totals=dict(processes=2,samples=6,first=100,last=120,gpu_mean=25,gpu_active=24,
                    peak_mib=100,active_samples=5,max_temp=62,average_w=110,interval=4,
                    max_interval=4,monitor_duty=.75,device_kwh=2200/3600000,seconds={'a':12,'b':11})
        reconcile(points,ledger,totals)
        with self.assertRaisesRegex(ValueError,'monitor_duty'):
            reconcile(points,ledger,dict(totals,monitor_duty=.9))

    def test_monitor_gap_and_retry(self):
        from .telemetry import reconcile
        points=[[t,10*i,100,110,62] for i,t in enumerate((100,104,108,280,284,288))]
        ledger=[dict(plan='m100s16.plan',start=a,end=b,code=c,sha256='abc')
                for a,b,c in [(98,108,-1),(280,282,1),(283,295,0)]]
        totals=dict(processes=3,samples=6,first=100,last=288,gpu_mean=25,gpu_active=25,
                    peak_mib=100,active_samples=6,max_temp=62,average_w=110,interval=4,
                    max_interval=172,monitor_duty=15/188,device_kwh=1760/3600000,
                    seconds={'failed':12,'official':12})
        lock={'m100s16.plan':'abc'}
        r=reconcile(points,ledger,totals,lock)
        with self.assertRaisesRegex(ValueError,'plan SHA'):
            reconcile(points,ledger,totals,{'m100s16.plan':'xyz'})
        with self.assertRaisesRegex(ValueError,'attempt order'):
            reconcile(points,ledger[0::2],totals,lock)
        with self.assertRaisesRegex(ValueError,'interruption boundary'):
            reconcile(points,[dict(ledger[0],end=107.9),*ledger[1:]],totals,lock)
        self.assertEqual([x['code'] for x in r['interrupted']],[-1,1,0])
        self.assertEqual(r['observed_s'],16)
        self.assertEqual(r['gaps'][0]['seconds'],172)
        self.assertEqual(r['chunks'][0]['gap_s'],172)
        with self.assertRaisesRegex(ValueError,'device_kwh'):
            reconcile(points,ledger,dict(totals,device_kwh=188*110/3600000))
