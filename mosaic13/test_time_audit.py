import unittest

if __package__:
    from .time_audit import telemetry, observed_training, timeline, dev_estimate, check_trace, timed_reserve, TIMED_ORDER, long_reserve, long_admission, match_timed_queue, batch_admission
else:
    from time_audit import telemetry, observed_training, timeline, dev_estimate, check_trace, timed_reserve, TIMED_ORDER, long_reserve, long_admission, match_timed_queue, batch_admission


class TestTimeline(unittest.TestCase):
    def test_sampling_gap(self):
        queue = [dict(name='model',start=0,end=10,ok=True)]
        runs = {'model':dict(rows=[dict(event='train',step=i,utc_epoch=i,train_s=i*.8)
                                    for i in (1,3,7,9)])}
        rows = observed_training(queue,runs,2,8)
        self.assertEqual(rows[0][:3],('model',3,7))
        self.assertAlmostEqual(rows[0][3],3.2)
        self.assertEqual(observed_training(queue,runs,2,6),[])

    def test_device(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as folder:
            path = Path(folder)/'telemetry.csv'
            rows = ['utc,util_percent,used_MiB,temperature_C,power_W'] + [
                f'1970-01-01T00:00:0{i}Z,{10*i},{i},61,205' for i in range(5)]
            path.write_text('\n'.join(rows))
            result = telemetry(path, [(0,1),(1,2)])
            self.assertEqual((result['inside'],result['utilization'],result['peaks']), (3,10,(4,61,205)))
            self.assertEqual((result['after'],result['after_peak']),(2,40))
            self.assertEqual(telemetry(path,[(0,1),(4,5)])['after'],0)
            path.write_text('\n'.join(rows+[rows[-1]]))
            with self.assertRaises(ValueError):
                telemetry(path, [(0,4)])

    def test_batch_admission(self):
        extra = dict(utc='2026-12-16T10:19:00Z',go=False)
        decision = dict(utc='2026-12-16T10:23:30Z',remaining=210,required=210,go=True)
        row = dict(command=['bench','batched/b16_17.jsonl'],start=1797416650,end=1797416662,ok=True)
        self.assertEqual(batch_admission(decision,extra,[],[row]),1)
        with self.assertRaisesRegex(ValueError,'timed completion'):
            batch_admission(decision,dict(extra,go=True),[],[row])
        skip = dict(decision,utc='2026-12-16T10:23:31Z',remaining=209,go=False)
        self.assertEqual(batch_admission(skip,extra,[],[]),0)
        with self.assertRaisesRegex(ValueError,'launch order'):
            batch_admission(skip,extra,[],[row])

    def test_long_admission(self):
        log = '2026-12-16T10:05:27.3309712Z long_b required=771 remaining=1292.6690288'
        jobs = [dict(name='alt_89',end=1797415526),dict(name='long_evo_17',start=1797415528)]
        self.assertEqual(long_admission(log,jobs,(55.036,771))[2],1)
        for bad in ('',log+'\n'+log,log.replace('771','770'),log.replace('1292','1293')):
            with self.assertRaises(ValueError):
                long_admission(bad,jobs,(55.036,771))
        jobs[-1]['start'] -= 2
        with self.assertRaises(ValueError):
            long_admission(log,jobs,(55.036,771))

    def test_long_reserve(self):
        ids = [f'{kind}_{seed}' for kind in ('evo','evo_random','evo_matched','alt')
               for seed in (17,29,43,61,73,89) if kind!='alt' or seed>43]
        jobs = [dict(name=k,start=0,end=52,ok=True) for k in ids]
        self.assertIsNone(long_reserve(jobs[:-1]))
        self.assertEqual(long_reserve(jobs),(52,760))
        jobs[-1]['end'] = 55.25
        self.assertEqual(long_reserve(jobs),(55.25,773))
        jobs[0]['end'] = 90
        self.assertEqual(long_reserve(jobs),(90,1136))
        with self.assertRaisesRegex(ValueError,'invalid long B'):
            long_reserve(jobs+jobs[:1])

    def test_timed_process_mapping(self):
        row = dict(job='shared_17',start_epoch=1,utc_epoch=49,evaluation_end_epoch=50)
        job = dict(name='shared_17',ok=True,start=0,end=51,peak=2048)
        self.assertEqual(match_timed_queue([row],[job]),
                         [dict(row,process_s=51,peak_bytes=2048)])
        self.assertEqual(match_timed_queue([row],[dict(job,ok=False)]),[row])
        for patch in (dict(start=2),dict(end=49),dict(peak=0)):
            with self.assertRaisesRegex(ValueError,'process bounds'):
                match_timed_queue([row],[dict(job,**patch)])
        for other in (dict(job,start=52,end=103),dict(job,name='tied_17',start=50,end=101)):
            with self.assertRaisesRegex(ValueError,'process order'):
                match_timed_queue([row],[job,other])

    def test_timed_reserve(self):
        jobs = [dict(name=name,start=i*52,end=i*52+49,ok=True)
                for i,name in enumerate(TIMED_ORDER[:12])]
        self.assertEqual(timed_reserve(jobs),(52,370))
        jobs[-1]['end'] += 9.25
        decision = dict(utc='2026-12-16T10:20:12Z',p=61.25,required=408,remaining=408,
                        go=True,order=TIMED_ORDER[12:])
        self.assertEqual(timed_reserve(jobs,decision),(61.25,408))
        extended = [dict(name=f'{kind}_{s}',end=1797416000,ok=True)
                    for kind in ('long_evo','long_evo_random') for s in (17,29,43)]
        timed_reserve(jobs,decision,extended)
        for bad in (extended[:-1], extended[:-1]+[dict(extended[-1],end=1797417000)]):
            with self.assertRaisesRegex(ValueError,'long B completion'):
                timed_reserve(jobs,decision,bad)
        decision.update(utc='2026-12-16T10:20:13Z',remaining=407,go=False)
        timed_reserve(jobs,decision)
        with self.assertRaisesRegex(ValueError,'admission'):
            timed_reserve(jobs,dict(decision,go=True))
        with self.assertRaisesRegex(ValueError,'initial timed queue'):
            timed_reserve(jobs[::-1])
        jobs[1]['start'] = 48
        with self.assertRaisesRegex(ValueError,'initial timed queue'):
            timed_reserve(jobs)

    def test_trace(self):
        row = dict(trace=[[2.4,0],[48.01,.003]], step=2, budget_s=48.,train_s=48.01,
                   before_last_s=2.4, overshoot_s=.01, tokens=16384,
                   tokens_s=16384/48.01,lr=.003)
        check_trace(row)
        for patch in (dict(trace=[[2.4,.003],[48.01,.003]]),dict(before_last_s=1),
                      dict(trace=[[48.,0],[48.01,.0003]]),dict(overshoot_s=.1)):
            with self.assertRaises(ValueError):
                check_trace(dict(row,**patch))

    def test_interpolation(self):
        points = [dict(train_s=t,nll_sum=2*t*t,n_tokens=2) for t in (1,3,6)]
        self.assertAlmostEqual(dev_estimate(points,2),4)
        self.assertAlmostEqual(dev_estimate(points[:2],2),5)
        with self.assertRaises(ValueError):
            dev_estimate(points,7)

    def test_overlapping_intervals(self):
        records = [(1,5),(2,3),(4,7),(7,8),(10,11),(15,18),(15,18)]
        self.assertEqual(timeline(records),dict(first=1,last=18,covered=11,gaps=6,longest=4))

    def test_invalid_intervals(self):
        for spans in ([],[(3,2)],[(1,float('nan'))]):
            with self.assertRaises(ValueError):
                timeline(spans)
