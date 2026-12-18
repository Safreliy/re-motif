import math
import unittest

from report.evidence import dev_ppl, frontier


class Evidence(unittest.TestCase):
    def test_pool(self):
        docs = [dict(doc_id=i, tokens=1, nll_sum=2) for i in range(60)]
        docs[0].update(tokens=321804, nll_sum=321804)
        expected = math.exp((321804+118)/321863)
        dev = dict(docs=docs, tokens=321863, nll_sum=321804+118, ppl=expected)
        self.assertAlmostEqual(dev_ppl(dev), expected)
        for key in ('nll_sum','tokens','ppl'):
            with self.assertRaises(ValueError):
                dev_ppl({**dev,key:1})
        docs[-1]['doc_id'] = 1
        with self.assertRaises(ValueError):
            dev_ppl(dev)

    def test_frontier(self):
        a, b, c, d, e = [dict(seconds=x,ppl=y) for x,y in [(1,4),(2,3),(1,5),(3,3),(2,3)]]
        self.assertEqual(frontier([c,b,d,e,a]), [a,b,e])

    def test_chart(self):
        from xml.etree import ElementTree
        from report.chart import pareto
        for delta in (0, 0.0001, 5):
            rows = [dict(run='a<&', variant='a<b', seconds=10, ppl=30),
                    dict(run='b', variant='v', seconds=10+delta, ppl=30-delta)]
            chart = ElementTree.fromstring(pareto(rows))
            self.assertEqual(len(chart.findall('.//circle')),2)
            self.assertEqual(chart.find('.//title').text[:3], 'a<&')

    def test_sections(self):
        from report.build import diagnostics
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(diagnostics(root, []), '')
            (root/'analysis').mkdir()
            (root/'analysis/matched.csv').write_text(
                'base,candidate,axis,cap,base_lo,base_hi,candidate_lo,candidate_hi,ppl_ratio\n'
                'a,b,seconds,6,5,7,6,6,0.95\n')
            (root/'analysis/tying.csv').write_text(
                'source,variant,step,role,tied,pairs,grad_cos,negative,weight_cos\n'
                'x,c_u,128,u,1,4,-0.5,3,1\n')
            (root/'runs/b').mkdir(parents=True)
            (root/'runs/b/probe.json').write_text('[{"mode":"<layer>","layer":0,"mean":1.0}]')
            common = dict(mode='train',precision='bf16',batch=16,A_path='x',B_path='y')
            (root/'runs/bench.jsonl').write_text('\n'.join(map(json.dumps,[
                dict(common,kind='excluded'),dict(common,kind='summary',ratio=[1.2,1.1,1.3],
                    blocks=7,complete=True,A=[100],B=[120])])))
            (root/'runs/bsmoke.jsonl').write_text(json.dumps(dict(common,kind='summary',
                ratio=[1.28,1.28,1.28],blocks=1,complete=True,A=[100],B=[128])))
            html = diagnostics(root,[dict(run='a',ppl=20),dict(run='b',ppl=19)])
            self.assertIn('Пробный запуск',html)
            self.assertNotIn('1.280 …',html)
            for value in ['интерполяция','-5.000%','-0.5','&lt;layer&gt;','исключено','1.200']:
                self.assertIn(value,html)
            with self.assertRaises(ValueError):
                diagnostics(root,[])

    def test_primary_summary(self):
        from report.build import summary, dev_intervals
        from tempfile import TemporaryDirectory
        from pathlib import Path
        pairs = [[seed,25,24.75,.99,1.07,1.06,1.24] for seed in range(170701,170704)]
        self.assertIn('+7.00%',summary(pairs))
        self.assertEqual(summary([]),'')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'dev_train.csv'
            path.write_text('split,baseline,candidate,seed,delta_pct,lo_pct,hi_pct,seed_sd_pct\n'+
                ''.join(f'dev,narrow,matrix+gate,{seed},-1,-2,0,0\n' for seed in [170701,170702,170703,'all']))
            self.assertIn('-1.000%',dev_intervals(path,pairs))
            pairs[1][3] = .97
            with self.assertRaises(ValueError):
                dev_intervals(path,pairs)

    def test_abba(self):
        from report.abba import rates, interval
        samples = [dict(side=side,seconds=64/speed,iterations=64,tok_s=speed)
                   for side,speed in zip('ABBA',[4,8,16,12])]
        row = dict(batch=1,mode='decode',samples=samples)
        self.assertEqual(rates(row),(8,12,1.5))
        self.assertEqual(interval([1.5]*7),(1.5,1.5,1.5))
        samples[1]['seconds'] *= 2
        with self.assertRaises(ValueError):
            rates(row)
        samples.reverse()
        samples[0]['side'] = 'B'
        with self.assertRaises(ValueError):
            rates(row)

    def test_pilots(self):
        from report.build import pilots
        variants = ['narrow']+['bank:'+v for v in 'narrow_gate whole whole_gate matrix matrix_gate independent128 independent128_gate'.split()]
        variants += ['modulation:b_'+v for v in 'group const layer pre post tilelayer tilecall'.split()]
        variants += ['tying:c_'+v for v in 'g u d gu gd ud gud clone private'.split()]
        rows = [dict(run='p_'+v.split(':')[-1],variant=v,steps=1024,requested=1024,seed=170701,
                     lr=.00075,budget=0,params=73425920,tokens=8388608,ppl=105) for v in variants]
        self.assertEqual(pilots(rows[:-1]),'')
        for row in rows:
            if row['run'] in ('p_b_group','p_c_gud'):
                row['ppl'] = 101
            if row['run']=='p_b_tilecall':
                row['ppl'] = 99
        self.assertIn('tying:c_gud_group',pilots(rows))
        self.assertEqual(pilots(rows),pilots(rows+[dict(rows[0],run='p_later',ppl=10)]))

    def test_interactions(self):
        from report.evidence import interactions
        rows = [dict(run=n,ppl=p,variant='tying:c_'+n,seed=170701,steps=1024,requested=1024,
                     lr=.00075,budget=0,tokens=8388608) for n,p in zip('abcd',[100,90,100,81])]
        rec = dict(mode='clone_group',runs='a|b|c|d',base_delta=math.log(.9),bank_delta=math.log(.81),
                   interaction=math.log(.9),ratio_of_ratios=.9)
        result, = interactions(rows,[rec])
        self.assertEqual((result[2],result[7]),('576','-10.000%'))
        for change in [dict(mode='group'),dict(interaction=0),dict(runs='a|b|d|c')]:
            with self.assertRaises(ValueError):
                list(interactions(rows,[dict(rec,**change)]))
        rows[-1]['seed'] += 1
        with self.assertRaises(ValueError):
            list(interactions(rows,[rec]))

    def test_lr_grid_and_reused_baseline(self):
        from report.build import learning_rates
        rows,grid = [],[]
        for v in ('narrow','bank:matrix_gate'):
            for lr in (.0005,.00075,.001):
                ppl = 100 if v=='narrow' or lr==.0005 else 101
                r = dict(variant=v,lr=lr,run=v+str(lr),seed=170701,steps=1024,requested=1024,
                         budget=0,tokens=8388608,ppl=ppl)
                rows.append(r)
                grid.append(dict(r,nll=math.log(ppl),selected=str(lr==(.00075 if v=='narrow' else .0005))))
        for name,index,ppl in [('n1a',1,25),('m_tuned',3,24)]:
            rows.append(dict(rows[index],run=name,ppl=ppl,steps=8192,requested=8192,tokens=67108864))
        tuned = [dict(base='n1a',candidate='m_tuned',seed=170701,base_lr=.00075,candidate_lr=.0005,
                      base_nll=math.log(25),candidate_nll=math.log(24),ppl_ratio=.96,axis=axis,
                      base_lo=1,base_hi=1,candidate_lo=1,candidate_hi=1,cap=1)
                 for axis in ('tokens','seconds','flops')]
        self.assertIn('-4.000%',learning_rates(rows,grid,tuned))
        self.assertNotIn('m_tuned',learning_rates(rows,grid,[]))
        with self.assertRaises(ValueError):
            learning_rates(rows,grid[:-1],[])
        grid[0]['selected']='True'
        with self.assertRaises(ValueError):
            learning_rates(rows,grid,[])

    def test_long_gate_chart(self):
        from report.build import gate_dynamics
        from report.chart import gate_chart
        from xml.etree import ElementTree
        points = [(i*1024,i-3.5,i-3.1) for i in range(1,9)]
        chart = ElementTree.fromstring(gate_chart(points))
        self.assertEqual(len(chart.findall('.//circle')),16)
        self.assertIn('3072 и 4096',gate_dynamics([(170701,points)]))
        self.assertNotIn('3072 и 4096',gate_dynamics([(170702,[(s,a,-b) for s,a,b in points])]))
        self.assertEqual(gate_dynamics([]),'')
        combined = gate_dynamics([(170701,points),(170702,[(s,-7,-2) for s,_,_ in points])])
        self.assertIn('зависит от seed',combined)
        self.assertIn('На всех восьми замерах',combined)
        self.assertEqual(combined.count('>-7</text>'),2)

    def test_decomposition(self):
        from report.build import decomposition
        rows = [dict(seed=seed,steps=8192,requested=8192,tokens=67108864,budget=0,lr=.00075,
                     variant=v,ppl=p) for seed in (170701,170702) for v,p in
                [('narrow',25),('bank:matrix',24),('bank:matrix_gate',24.5)]]
        html = decomposition(rows[:-1]+[dict(rows[-1],lr=.0005)])
        self.assertIn('seed — 1',html)
        self.assertNotIn('170702',html)
        for value in ['-4.000%','+2.083%','-2.000%']:
            self.assertIn(value,html)
        self.assertIn('Среднее геом.',decomposition(rows))

    def test_matrix_budget(self):
        from report.evidence import matrix_budget
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'matrix').mkdir()
            (root/'matrix/metrics.jsonl').write_text(''.join(
                '{"step":%d,"seconds":%d}\n'%(i*1024,i) for i in range(1,9)))
            candidate = dict(run='matrix',variant='bank:matrix',ppl=16,seconds=8)
            with patch('report.evidence.read',side_effect=lambda path:int(path.stem[4:])/1024), \
                 patch('report.evidence.dev_ppl',side_effect=lambda s:2**(s/2)):
                x,y,z = matrix_budget(root,dict(ppl=8,seconds=5.5),candidate)
                self.assertEqual(x,2)
                self.assertAlmostEqual(y,2**2.75/8)
                self.assertAlmostEqual(z,2**(4*478224384/591470592)/8)
                with self.assertRaises(ValueError):
                    matrix_budget(root,dict(ppl=8,seconds=10),candidate)

    def test_timed_pair(self):
        from report.build import timed_pair
        rows = [dict(run=k,variant=v,steps=s,tokens=s*8192,seconds=420.01,wall=423,ppl=p,
                     seed=170701,lr=.00075,budget=420)
                for k,v,s,p in [('n_420','narrow',4000,40),('m_420','bank:matrix_gate',3200,44)]]
        self.assertEqual(timed_pair(rows[:1]),'')
        self.assertIn('+10.000%',timed_pair(rows))
        rows[-1]['seconds']=419
        with self.assertRaises(ValueError):
            timed_pair(rows)

    def test_followup(self):
        from report.build import followup
        from unittest.mock import patch
        rows = [dict(run=v,seed=170702,variant=v,lr=lr,budget=0,steps=8192,requested=8192,ppl=p,
                     seconds=420.01,tokens=8192*8192)
                for v,lr,p in [('narrow',.00075,25),('bank:matrix_gate',.0005,24)]]
        common = dict(base='narrow',candidate='bank:matrix_gate',base_lr=.00075,candidate_lr=.0005)
        repeat = [dict(common,seed=170702,axis=k,ppl_ratio=.96) for k in ('tokens','seconds','flops')]
        with patch('report.build.matrix_budget',return_value=(.96,.96,.96)):
            self.assertIn('-4.000%',followup(rows,None,repeat,[]))
            for key,value in [('seed',170701),('candidate_lr',.00075),('ppl_ratio',1)]:
                with self.assertRaises(ValueError):
                    followup(rows,None,[dict(repeat[0],**{key:value}),*repeat[1:]],[])
        for row in rows:
            row.update(seed=170701,budget=420)
        timed = [dict(common,seed=170701,target=420,base_s=420.01,candidate_s=420.01,
                      base_ppl=25,candidate_ppl=24,ppl_ratio=.96,token_ratio=1,flop_ratio=591544320/478224384)]
        self.assertIn('420 секунд',followup(rows,None,[],timed))
        timed[0]['target']=400
        with self.assertRaises(ValueError):
            followup(rows,None,[],timed)

    def test_joint(self):
        from report.build import joint
        arms = ('bank:matrix','modulation:b_group','tying:c_gud','tying:c_gud_group')
        rows = [dict(steps=1024,requested=1024,tokens=8388608,lr=.00075,budget=0,seed=seed,
                     variant=v,ppl=p) for seed,end in [(170701,95),(170702,85)]
                for v,p in zip(arms,[100,90,100,end])]
        self.assertIn('Знак взаимодействия изменился',joint(rows))
        self.assertNotIn('Знак взаимодействия изменился',joint(rows[:-1]))
        self.assertEqual(joint(rows[:3]),'')

    def test_final_table(self):
        from report.build import final_section
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'paired.csv'
            head = 'split,baseline,candidate,seed,docs,tokens,ppl_base,ppl_candidate,delta_pct,lo_pct,hi_pct,seed_sd_pct\n'
            path.write_text(head+'dev,narrow,matrix+gate,all,60,965589,20,19,-5,-6,-4,0\n')
            self.assertEqual(final_section(path),'')
            rows = ''.join(f'sealed,narrow,matrix+gate,{seed},128,690241,20,19,-5,-6,-4,\n'
                           for seed in (170701,170702,170703))
            path.write_text(head+rows+'sealed,narrow,matrix+gate,all,128,2070723,20,19,-5,-6,-4,0\n')
            self.assertIn('Повторная проверка',final_section(path))
            path.write_text(head+rows)
            with self.assertRaises(ValueError):
                final_section(path)

class SupplementaryTests(unittest.TestCase):
    def test_incomplete_logs(self):
        from pathlib import Path
        import json
        import tempfile
        from report.build import supplementary
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'repeat16fp32.jsonl'
            path.write_bytes(b'{"kind":"config"}\n{"kind":')
            self.assertIn('исключён', supplementary(Path(tmp)))
            key = dict(mode='train', precision='fp32', batch=16, A_path='A', B_path='B')
            events = [dict(kind='config', args=dict(seconds=300, blocks=21)),
                      *[dict(key,kind='abba',block=i) for i in range(19)],
                      dict(key,kind='summary',complete=False,blocks=19),dict(kind='end')]
            path.write_text('\n'.join(map(json.dumps,events)))
            html = supplementary(Path(tmp))
            self.assertIn('19 из 21',html)
            self.assertIn('300 с (complete=false)',html)
            self.assertNotIn('<table',html)
