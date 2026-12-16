"""Report and raw audit checks. Integration tests require the exported raw/ tree."""
import math
import os
import json
from pathlib import Path
from html.parser import HTMLParser
import unittest
from xml.etree import ElementTree

if __package__:
    from .probe_audit import probe_rows, match_gradients, learned_changes
    from .report import build, ROOT, decisions, direct_time, regime_summary
    from .audit import collect, estimate, bench_seed, width_groups, verify_retained, reserve_pairs, ALT_ROUTES, extra_group, evolution_history, repeated_addresses, repeat_series, motif_pairs, stage_interaction, dev_subset, AUTO_ROUTES
    from .figures import assembly, curves, paired_effects, port_triples
else:
    from probe_audit import probe_rows, match_gradients, learned_changes
    from report import build, ROOT, decisions, direct_time, regime_summary
    from audit import collect, estimate, bench_seed, width_groups, verify_retained, reserve_pairs, ALT_ROUTES, extra_group, evolution_history, repeated_addresses, repeat_series, motif_pairs, stage_interaction, dev_subset, AUTO_ROUTES
    from figures import assembly, curves, paired_effects, port_triples


RAW = Path(os.environ.get('MOSAIC13_RAW', ROOT / 'raw'))


class Offline(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), set()

    def close(self):
        super().close()
        if self.links - self.ids:
            raise ValueError(f'broken anchors: {self.links - self.ids}')

    def handle_starttag(self, tag, attrs):
        if tag in ('script','link','iframe','object','embed','base','form'):
            raise ValueError(f'external or active content: {tag}')
        for key, value in attrs:
            if key=='id':
                if not value or value in self.ids:
                    raise ValueError('duplicate or empty id')
                self.ids.add(value)
            if tag=='a' and key=='href' and value and value.startswith('#') and len(value)>1:
                self.links.add(value[1:])
                continue
            if key.startswith('on') or key in ('src','srcset','href','xlink:href','data'):
                raise ValueError(f'unexpected external reference: {tag}.{key}')

    def handle_data(self, data):
        if '@import' in data or 'url(' in data:
            raise ValueError('external CSS resource')


class TestReport(unittest.TestCase):
    def test_alternate_subsets(self):
        if not (RAW/'runs/auto_61/metrics.jsonl').exists():
            self.skipTest('repeat absent')
        logs = collect(RAW,read_test=False)
        auto = logs['auto_61']
        cfg = dict(auto['config'],model=dict(auto['config']['model'],motif_routes=ALT_ROUTES))
        alt = dict(auto,config=cfg,rows=[dict(auto['rows'][0],routes=ALT_ROUTES)])
        pairs = reserve_pairs(dict(auto_61=auto,alt_61=alt,flat_61=logs['flat_61']))
        self.assertEqual(pairs['auto / alt',8]['tokens'],282176)
        self.assertEqual(pairs['auto / alt',8]['timed']['ratio'],1.)
        self.assertEqual(pairs['alt / flat',0]['tokens'],321863)
        cfg['seed'] = 89
        with self.assertRaisesRegex(ValueError,'reserve control'):
            reserve_pairs(dict(auto_61=auto,alt_61=alt,flat_61=logs['flat_61']))

    def test_scale_and_duration_controls(self):
        cfg = dict(model=dict(kind='shared'),lr=.003,save=True,seed=17,batch=32,
                   steps=4096,eval_every=512)
        base = dict(config=cfg,rows=[dict(routes=[[1]],data_sha256='a')],tokens=33554432,test=None)
        model = dict(kind='shared',d=384,layers=8,heads=6,hidden=1152,blocks=16,ports=4)
        routes = [[(4*i+j+i//4)%16 for j in range(4)] for i in range(8)]
        large = dict(base,config=dict(cfg,model=model,save=False),rows=[dict(routes=routes,data_sha256='a')])
        long = dict(base,config=dict(cfg,steps=8192,eval_every=1024,save=False),tokens=67108864)
        runs = dict(shared_17=base,large_shared_17=large,long_shared_17=long)
        for name in ('large_shared','long_shared'):
            self.assertIn(17,extra_group(runs,name))
        large['rows'].append(dict(routes=routes[::-1]))
        with self.assertRaisesRegex(ValueError,'scale or duration'):
            extra_group(runs,'large_shared')
        large['rows'].pop()
        model['ports'] = 8
        long['rows'] = [dict(routes=[[2]],data_sha256='a')]
        for name in ('large_shared','long_shared'):
            with self.assertRaisesRegex(ValueError,'scale or duration'):
                extra_group(runs,name)

    def test_timed_cohorts(self):
        from unittest.mock import patch
        if __package__:
            from .time_audit import TIMED_ORDER
        else:
            from time_audit import TIMED_ORDER
        self.assertEqual(TIMED_ORDER[:12], ['shared_17','tied_17','dense_17','narrow_17',
                                             'narrow_29','dense_29','tied_29','shared_29',
                                             'dense_43','shared_43','narrow_43','tied_43'])
        self.assertEqual([seed for seed in (17,29,43,61,73,89)
                          if TIMED_ORDER.index(f'shared_{seed}') < TIMED_ORDER.index(f'dense_{seed}')],
                         [17,73,89])
        self.assertEqual(TIMED_ORDER[12:],['dense_61','shared_61','shared_73','dense_73','shared_89','dense_89'])
        records = []
        for name in TIMED_ORDER:
            kind,seed = name.split('_')
            docs = [dict(id=i,n_tokens=1,nll_sum=4.) for i in range(2)]
            records.append(dict(job=name,kind=kind,seed=int(seed),order=len(records),step=2,tokens=16384,trace=[[2.4,0],[48.,.003]],
                                train_s=48.,overshoot_s=0.,ppl=math.exp(4),docs=docs,n_tokens=2,nll_sum=8.))
        with patch.dict(direct_time.__globals__,timed_runs=lambda *_:records):
            runs = {r['job']:dict(seconds=45.,tokens=33554432,speed=1.,
                                  curve=[dict(r,event='dev',train_s=45.)]) for r in records}
            records[0]['tokens'] //= 2
            html = direct_time(RAW/'test_empty',runs)
            self.assertIn('Скорость на шаге 2',html)
            self.assertIn('Прямой замер и оценка по кривой',html)
            self.assertIn('45.00 / 45.00 / 45.00',html)
            self.assertIn('раньше dense в 3 из 6 пар',html)
            self.assertIn('раньше dense в 1 из 3 пар',html)
            self.assertIn('раньше dense в 2 из 3 пар',html)
            self.assertIn('-20.630%',html)
            self.assertIn('Проверено 12 из 12',html)
            self.assertIn('17, 29, 43, 61, 73, 89',html)
            records.pop()
            html = direct_time(RAW/'test_empty',None)
            self.assertNotIn('17, 29, 43, 61, 73, 89',html)
            self.assertIn('61, 73',html)

    def test_repeat_marker(self):
        data = {'dense':[dict(curve=[dict(tokens=67108864,train_s=80,nll_sum=4,n_tokens=1)])]}
        chart = curves(data,repeat_at=40250412)
        ElementTree.fromstring(chart)
        self.assertIn('Повтор целей',chart)
        self.assertNotIn('Повтор целей',curves(data))
        with self.assertRaises(ValueError):
            curves(data,seconds=True,repeat_at=40)

    def test_low_rate_control(self):
        cfg = dict(model=dict(kind='shared'),lr=.003,save=True)
        base = dict(config=cfg,rows=[dict(routes=[[1]],data_sha256='a')],tokens=33554432,budget={})
        low = dict(base,config=dict(cfg,save=False,lr=.0015),test=None,rows=[dict(routes=[1],data_sha256='a')])
        runs = dict(shared_17=base,lowlr_shared_17=low)
        self.assertEqual(extra_group(runs,'lowlr_shared'),{17:low})
        low['config']['lr'] = .003
        with self.assertRaisesRegex(ValueError,'half-rate'):
            extra_group(runs,'lowlr_shared')

    def test_weighted_repeats(self):
        if not (RAW/'runs/evo_random_89/metrics.jsonl').exists():
            self.skipTest('six pairs absent')
        logs = collect(RAW,read_test=False)
        pairs = [[repeated_addresses(logs[f'{kind}_{s}']) for s in (17,29,43,61,73,89)]
                 for kind in ('evo','evo_random')]
        self.assertEqual([sum(r[0] for r in group) for group in pairs],[2048,28676])
        self.assertEqual(sum(a!=b for x,y in zip(*pairs) for a,b in zip(x[2],y[2])),21)

    def test_long_evolution_schedule(self):
        if not (RAW/'runs/evo_17/metrics.jsonl').exists():
            self.skipTest('primary evolution absent')
        base = collect(RAW,read_test=False)['evo_17']
        cfg = dict(base['config'],steps=8192,eval_every=1024,save=False)
        long = dict(base,config=cfg,tokens=67108864,test=None)
        runs = dict(evo_17=base,long_evo_17=long)
        with self.assertRaisesRegex(ValueError,'duplicate schedule'):
            extra_group(runs,'long_evo')
        events = [r for r in long['rows'] if r['event']=='evolution']
        for index,row in enumerate(events,1):
            row['step'] = row['events'][0]['step'] = 8192*index//10
        self.assertIn(17,extra_group(runs,'long_evo'))
        cfg['evolution'] = dict(random=True)
        with self.assertRaisesRegex(ValueError,'long B control'):
            extra_group(runs,'long_evo')

    def test_stage_interaction(self):
        def cell(loss):
            docs = [dict(id=i,n_tokens=i+1,nll_sum=loss*(i+1)) for i in range(60)]
            dev = dict(n_tokens=1830,nll_sum=1830*loss,ppl=math.exp(loss),docs=docs)
            return {17:dict(rows=[dict(routes=[[1]],data_sha256='x')],tokens=33554432,budget={},curve=[dev])}
        groups = dict(hier=cell(4),hier_scale=cell(3),hier_skip=cell(3),hier_both=cell(1.75))
        self.assertEqual(stage_interaction(groups,'hier'),{17:-.25})
        groups['hier_skip'][17]['rows'][0]['routes'] = [[2]]
        with self.assertRaisesRegex(ValueError,'factorial control'):
            stage_interaction(groups,'hier')

    def test_motif_document_identity(self):
        docs = [dict(id=i,n_tokens=1,nll_sum=3 if i<8 else 1) for i in reversed(range(60))]
        row = dict(docs=docs,n_tokens=60,nll_sum=76,ppl=math.exp(76/60))
        subset = dev_subset(row,8)
        self.assertEqual((subset['n_tokens'],subset['nll_sum']),(52,52))
        docs[0]['id'] = 60
        with self.assertRaisesRegex(ValueError,'unexpected motif dev set'):
            dev_subset(row,8)

    def test_motif_excludes_skip(self):
        extra = dict(name='flat_skip_61',config=dict(seed=61,model=dict(kind='flat',stage_skip=True)))
        self.assertEqual(motif_pairs({'flat_skip_61':extra}),{})
        wrong = dict(name='auto_61',config=dict(seed=61,model=dict(kind='hier',motif_routes=AUTO_ROUTES[::-1])))
        with self.assertRaisesRegex(ValueError,'wrong selected motif'):
            motif_pairs({'auto_61':wrong})

    def test_dev_only_does_not_read_test(self):
        from tempfile import TemporaryDirectory
        from shutil import copyfile
        if not (RAW/'runs/dense_17/metrics.jsonl').exists():
            self.skipTest('primary run absent')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('data/data.json','runs/dense_17/metrics.jsonl'):
                (root/name).parent.mkdir(parents=True)
                copyfile(RAW/name,root/name)
            (root/'runs/dense_17/test.jsonl').write_text('not a JSON log')
            self.assertIsNone(collect(root,read_test=False)['dense_17']['test'])
            with self.assertRaises(ValueError):
                collect(root,read_test=True)
            invalid = root/'runs/dense_17/test.jsonl'
            invalid.rename(invalid.with_suffix('.ignore'))
            with self.assertRaisesRegex(ValueError,'full sealed'):
                build(root,with_lm_test=True)

    def test_repeat_control(self):
        source = dict(config=dict(model=dict(kind='shared'),seed=17,save=True,steps=4096),
                      rows=[dict(data_sha256='corpus')],budget=dict(params=3804416),
                      test=None,tokens=33554432)
        new = dict(source,config=dict(source['config'],seed=61,save=False))
        runs = dict(shared_17=source, shared_61=new)
        self.assertEqual(repeat_series(runs)['shared'],{61:new})
        new['config']['steps'] = 8192
        with self.assertRaises(ValueError):
            repeat_series(runs)

    @unittest.skipUnless((RAW/'runs/hier_17/probe_hierarchy.json').exists(), 'probes unavailable')
    def test_interventions(self):
        blocks,pairs,stages = probe_rows(RAW,collect(RAW))
        self.assertEqual(len(blocks),3+int((RAW/'runs/nearby_17/diagnose.json').is_file()))
        self.assertEqual(sum(row[1] for row in pairs),16)
        self.assertEqual([row[4] for row in stages],['+0.99884','+0.24099','+0.01946','-0.00158'])

    @unittest.skipUnless((RAW/'runs/nearby_17/diagnose.json').exists(), 'nearby unavailable')
    def test_nearby(self):
        a,b = [json.loads((RAW/'runs'/name/'diagnose.json').read_bytes())
               for name in ('shared_17','nearby_17')]
        med,changes = match_gradients(a,b)
        self.assertEqual([round(x,3) for x in med],[.228,.405])
        self.assertEqual(sum(x>0 for x in changes['closer']),17)
        self.assertEqual(sum(x<0 for x in changes['farther']),4)
        b['conflict'][0]['slots'][0][1]=99
        with self.assertRaises(ValueError):
            match_gradients(a,b)

    @unittest.skipUnless((RAW/'runs/learned_43/metrics.jsonl').exists(), 'learned unavailable')
    def test_learned(self):
        runs = collect(RAW,read_test=False)
        self.assertEqual([learned_changes(runs[f'learned_{s}']) for s in (17,29,43)],
                         [5081,4826,4978])
        runs['learned_17']['rows'][-1]['graph']['visits'][0][0]+=1
        with self.assertRaises(ValueError):
            learned_changes(runs['learned_17'])

    def test_paired_graph(self):
        for seeds in ((17,29,43),(17,29,43,61,73,89)):
            entry = dict(by_seed=dict.fromkeys(seeds,1.01),ratio=1.01,ci95=[.97,1.04])
            graph = paired_effects({'a & b':entry},'Effect')
            root = ElementTree.fromstring(graph)
            points = [c for c in root.findall('.//{*}circle') if len(c)]
            self.assertEqual(len(points),len(seeds))
            self.assertEqual(len({c.attrib['cy'] for c in points}),len(seeds))
            Offline().feed(graph)
            with self.assertRaises(ValueError):
                paired_effects({'a':entry,'b':dict(entry,by_seed={})},'Effect')

    def test_decisions(self):
        a = dict(params=80,bytes=320)
        b = dict(params=100,bytes=400)
        comp = dict(by_seed={17:1,29:1,43:1}, ratio=1.,ci95=[.99,1.01],speed_ratio=1.2)
        self.assertEqual(decisions(comp,a,b)[:3], ['да','—','да'])
        comp['timed'] = dict(comp,ratio=.969,ci95=[.95,.99])
        self.assertEqual(decisions(comp,a,a)[1], 'неустойчиво')

    def test_regime_summary(self):
        groups = {prefix+k:{s:dict(ppl=100.) for s in (17,29,43)}
                  for prefix in ('','long_','large_')
                  for k in ('shared','dense','independent','tied','narrow')}
        groups['large_shared'][43]['ppl'] = 121.
        html = regime_summary(groups)
        self.assertEqual(html.count('+0.00% … +10.00%'),4)
        self.assertEqual(html.count('384 · 4096'),4)
        del groups['large_dense'][43]
        self.assertEqual(regime_summary(groups),'')

    def test_retained_checkpoint(self):
        record = dict(name='independent_17',path='runs/independent_17/last.pt',sha256='a'*64,bytes=123)
        check = dict(record,path='D:/MosaicXIII/'+record['path'],utc='2026-12-16T09:01:41.5012861Z')
        verify_retained(record,check,1797405422.)
        for patch in (dict(sha256='b'*64),dict(bytes=122),dict(path='runs/other/last.pt'),
                      dict(name='other'),dict(utc='2025-01-01T00:00:00Z')):
            with self.assertRaisesRegex(ValueError,'retained checkpoint'):
                verify_retained(record,dict(check,**patch),1797405422.)

    def test_port_triples(self):
        routes = [[(16*i+j+i//2)%32 for j in range(16)] for i in range(6)]
        chart = ElementTree.fromstring(port_triples([('ports16',routes)]))
        self.assertEqual(len(chart.findall('.//{*}rect')),20)
        counts = [int(el.text) for el in chart.findall('.//{*}text') if int(el.attrib['y'])>29 and el.text.isdigit()]
        self.assertEqual(sorted(counts),[1,1,1,1,14,14])
        routes[0].pop()
        with self.assertRaises(ValueError):
            port_triples([('ports16',routes)])

    def test_width_map_preserves_port_order(self):
        cfg = dict(model=dict(kind='shared',blocks=8),seed=17,save=True)
        changed = dict(cfg,model=dict(kind='shared',ports=2,blocks=4),save=False)
        routes = [[0,1],[2,3],[1,2],[3,0],[2,3],[0,1]]
        base = dict(config=cfg,budget=estimate(cfg),tokens=33554432)
        run = dict(config=changed,budget=estimate(changed),tokens=33554432,test=None,
                   rows=[dict(routes=routes)])
        runs = dict(shared_17=base,ports2_17=run)
        self.assertIn(17,width_groups(runs)['ports2'])
        routes[0].reverse()
        with self.assertRaisesRegex(ValueError,'wrong width map'):
            width_groups(runs)

    def test_batch_latency(self):
        names = ['dense','shared','narrow','tied','independent','evo','evo_random','hier','flat']
        for batch in (1,16,64):
            rows = [dict(run=name+'_17',round=r,position=p,batch=batch,prompt=128,decode=32,
                         repeat=8,warmup=2,device='cuda',dtype='torch.bfloat16',
                         kv_bytes=1572864*batch,kv_relative_error=.001,
                         prefill_s=.008,decode_s=.064,prefill_tokens_s=16000*batch,
                         decode_tokens_s=500*batch)
                    for r in range(10) for p,name in enumerate(names[::-1] if r%2 else names)]
            self.assertFalse(bench_seed(rows[:-1],17,batch=batch))
            record = bench_seed(rows,17,batch=batch)['shared']
            self.assertEqual(record['step_ms'],2)
            self.assertEqual(record['decode'],500*batch)
            for patch in (dict(kv_relative_error=.05),dict(kv_bytes=123),
                          dict(run='shared_17'),dict(decode_tokens_s=1)):
                with self.assertRaises(ValueError):
                    bench_seed([dict(rows[0],**patch)]+rows[1:],17,batch=batch)

    def test_budgets(self):
        for kind, width, params, state_bytes, flops in [
            ('dense',768,6163712,24654848,13110272),
            ('independent',768,6163712,24655040,13110272),
            ('shared',768,3804416,15217856,13110272),
            ('learned',768,3804464,15218864,13110272),
            ('tied',768,3804416,15217664,13110272),
            ('dense',256,3804416,15217664,8391680)]:
            b = estimate(dict(model=dict(kind=kind, hidden=width)))
            self.assertEqual((b['params'], b['bytes'], b['flops_per_token']),
                             (params, state_bytes, flops))

    def test_navigation(self):
        for invalid in ('<a href="#missing">', '<p id="x"><p id="x">', '<a href="https://example.org">'):
            with self.assertRaises(ValueError):
                parser = Offline()
                parser.feed(invalid)
                parser.close()
        parser = Offline()
        parser.feed((ROOT/'REPORT-MOSAIC-13.html').read_text(encoding='utf8'))
        parser.close()
        self.assertTrue({'test','stability','timed','speed','time','a','b','c','transfer','protocol'} <= parser.links)

    def test_offline(self):
        html = (ROOT/'REPORT-MOSAIC-13.html').read_text(encoding='utf8')
        parser = Offline()
        parser.feed(html)
        parser.close()
        self.assertGreaterEqual(html.count('<svg '), 3)
        with self.assertRaises(ValueError):
            Offline().feed('<img src="external">')

    @unittest.skipUnless((RAW/'data/data.json').exists(), 'raw data unavailable')
    def test_real_logs(self):
        logs = collect(RAW)
        self.assertEqual([e['active'] for e in evolution_history(logs['pevo'])],
                         [7,8,7,8,7,8])
        for variant in ('phier', 'pshared', 'pevo'):
            ElementTree.fromstring(assembly(logs[variant]))
        for seconds in (True, False):
            ElementTree.fromstring(curves({'dense':[logs['tunedense30']],
                                           'shared':[logs['tuneshared30']]},seconds))
        html = build(RAW)
        parser = Offline()
        parser.feed(html)
        parser.close()
        self.assertIn('90.44', html)
