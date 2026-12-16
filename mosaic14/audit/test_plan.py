import math
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .plan import verify_scale_order, verify_job, scale_jobs, read_run, check_history
    from .test_campaign import training
else:
    from plan import verify_scale_order, verify_job, scale_jobs, read_run, check_history
    from test_campaign import training


class JobWindow(unittest.TestCase):
    def test_job(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            name = 'hier_both_101'
            cfg = training(raw,name,'hier_both',101,0,.0015)['config']
            path = raw/name/'metrics.jsonl'
            rows = list(map(json.loads,path.read_bytes().splitlines()))
            for row,t in zip(rows,[10,20,21,22]):
                row['utc_epoch'] = t
            path.write_text('\n'.join(map(json.dumps,rows)))
            rc = raw/(name+'.rc')
            rc.write_text('0')
            verify_job(raw,name,cfg,9,23)
            for start,stop in [(11,23),(9,21)]:
                with self.assertRaisesRegex(ValueError,'queue window'):
                    verify_job(raw,name,cfg,start,stop)
            with self.assertRaisesRegex(ValueError,'actual config'):
                verify_job(raw,name,dict(cfg,lr=.003),9,23)
            rc.write_text('1')
            with self.assertRaisesRegex(ValueError,'return code'):
                verify_job(raw,name,cfg,9,23)

    def test_scale_order(self):
        labels = ['hier_both','flat_both','narrow','wide','two_stage','c_slow']
        order = ['earlier']*132
        for suffix,group in [('197_0.0015',labels),('197_0.003',labels[::-1]),
                             ('101',labels),('113',labels[::-1])]:
            order.extend(f'large_{name}_{suffix}' for name in group)
        verify_scale_order(order[:144],'c_slow')
        verify_scale_order(order,'c_slow')
        for i in (131,132,139,144,151):
            changed = order.copy()
            changed[i],changed[i+1] = changed[i+1],changed[i]
            with self.assertRaisesRegex(ValueError,'scale'):
                verify_scale_order(changed,'c_slow')

    def test_scale(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            configs, records = {}, {}
            for item in ('hier_both','flat_both','narrow','wide','two_stage','c_slow'):
                name = 'large_'+item
                cells = []
                for rate in (.0015,.003):
                    key = f'{name}_197_{rate}'
                    cfg = training(raw,key,name,197,0,rate)['config']
                    configs[key] = cfg
                    r = read_run(raw/key/'metrics.jsonl')
                    cells.append(dict(seed=197,lr=rate,run=key,metrics_sha256=r['sha256'],
                                      nll=r['nll'],ppl=r['ppl'],train_s=r['seconds'],tokens_s=r['speed']))
                records[name] = dict(name=name,cells=cells,lr=.003,
                    config={k:v for k,v in cfg.items() if k not in ('seed','lr')},
                    mean_dev_nll={str(c['lr']):c['nll'] for c in cells},
                    high_vs_low_pct=100*math.expm1(cells[1]['nll']-cells[0]['nll']))
            remote = raw/'scale_selection_gpu.json'
            local = raw/'selection_large.json'
            self.assertEqual(scale_jobs(raw,raw,configs),{})
            for single in (remote,local):
                single.write_text(json.dumps(records))
                with self.assertRaisesRegex(ValueError,'incomplete scale selection export'):
                    scale_jobs(raw,raw,configs)
                single.unlink()
            remote.write_text(json.dumps(records))
            local.write_text(json.dumps(records))
            jobs = scale_jobs(raw,raw,configs)
            self.assertEqual(len(jobs),12)
            self.assertEqual(jobs['large_narrow_113'],dict(configs['large_narrow_197_0.003'],
                                                          seed=113,save=True))
            pct = records[name]['high_vs_low_pct']
            for steps in (1,2):
                records[name]['high_vs_low_pct'] = pct + steps*math.ulp(pct)
                local.write_text(json.dumps(records))
                if steps==1:
                    self.assertEqual(scale_jobs(raw,raw,configs),jobs)
                else:
                    with self.assertRaisesRegex(ValueError,'selections differ'):
                        scale_jobs(raw,raw,configs)
            records[name]['high_vs_low_pct'] = pct
            records[name]['lr'] = .0015
            local.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError,'selections differ'):
                scale_jobs(raw,raw,configs)
            remote.write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError,'chosen LR'):
                scale_jobs(raw,raw,configs)

    def test_pin_history(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'history.json'
            self.assertEqual(check_history(path,{'a':'old'},True),1)
            initial = path.read_bytes()
            for changed in ({'a':'new'},{'b':'ok'}):
                with self.assertRaisesRegex(ValueError,'changed training log a'):
                    check_history(path,changed,True)
                self.assertEqual(path.read_bytes(),initial)
            self.assertEqual(check_history(path,{'a':'old','b':'ok'}),1)
            self.assertEqual(path.read_bytes(),initial)
            self.assertEqual(check_history(path,{'a':'old','b':'ok'},True),2)
