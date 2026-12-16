"""Synthetic training and evaluation files only. No model or corpus access."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .campaign import roster, sha, SOURCE, SEALED, campaign, preflight, verified_counts, plan_hashes
    from .report import runs, sealed_section, progress, threshold_summary, main_test, main_dev
    from .test_paired import journal
else:
    from campaign import roster, sha, SOURCE, SEALED, campaign, preflight, verified_counts, plan_hashes
    from report import runs, sealed_section, progress, threshold_summary, main_test, main_dev
    from test_paired import journal


def scores(n, loss, count):
    docs = [dict(id=i,n_tokens=n//count+(i<n%count)) for i in range(count)]
    for d in docs:
        d['nll_sum'] = d['n_tokens']*loss
    return dict(docs=docs,n_tokens=n,nll_sum=n*loss,ppl=math.exp(loss))


def training(root,name,label,seed,wall,lr):
    rows = journal(seed,wall=bool(wall))
    start,train,dev,end = rows
    large = label.startswith('large_')
    model = dict(kind='dense', fixture=label.removeprefix('large_'),seq=256)
    routes = [[i] for i in range(6)]
    for event in (start, end):
        event.update(routes=routes, graph=dict(kind='dense', routes=routes))
    if large:
        model.update(seq=512,d=384,heads=6,hidden=384 if label=='large_narrow' else 1152)
    cfg = start['config']
    cfg.update(model=model,lr=lr,save=seed!=197,batch=8192//model['seq'],steps=4096)
    start.update(data_sha256=SOURCE)
    start['budget']['flops_per_token']=100
    steps = 4 if wall else 4096
    tokens = steps*8192
    for row in rows[1:]:
        row.update(step=steps,tokens=tokens)
    train.update(n_tokens=tokens,nll_sum=tokens,tokens_s=tokens/train['train_s'])
    if not wall:
        train['lr'] = lr * .1
    dev.update(scores(321863,3.1-lr,60),repeated_targets=0)
    end.update(mean_tokens_s=tokens/end['train_s'])
    path = root/name
    path.mkdir()
    (path/'metrics.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    fingerprint = sha(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode())
    return dict(name=name,config=cfg,config_sha256=fingerprint,checkpoint_sha256=sha(name.encode()),
                step=steps,tokens=tokens,train_s=end['train_s'],seed=seed)


class Frozen(unittest.TestCase):
    def test_progress_excludes_wrong_name_and_extra(self):
        a,b,c = {},{},{}
        data = dict(hier_both_101=a, extra_wall_c_fixed_101=b, large_hier_both_101=c)
        cohorts = {0:{'hier_both':{101:a}},48:{'c_fixed':{101:b}},'large':{'hier_both':{101:c}}}
        self.assertIn('2 из 138', progress(data,cohorts,'c_slow'))
        data['wrong_101'] = data.pop('hier_both_101')
        self.assertIn('1 из 138', progress(data,cohorts,'c_slow'))

    def test_partial_queue_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            key = 'hier_both_101'
            training(root,key,'hier_both',101,0,.0015)
            events = root/'events.jsonl'
            start,end = [1,'start',key],[2,'end',key,0]
            rc = root/(key+'.rc')
            for rows,code in [([start],None),([start],'0'),([start,end],None),
                              ([end],'0'),([start,end,start],'0'),([start,end],'1'),([start,end,end],'0'),
                              ([start,[2,'end',key,1]],'0'),([start,end],'0')]:
                events.write_text('\n'.join(map(json.dumps,rows)))
                if code is None:
                    rc.unlink(missing_ok=True)
                else:
                    rc.write_text(code)
                data,errors = runs(root)
                ok = rows==[start,end] and code=='0'
                self.assertEqual(key in data,ok)
                self.assertEqual(len(errors),int(not ok))

    def test_verdict_summary(self):
        rows = [['a','wide','устойчиво','—','нет'],
                ['b','wide','по точке','—','нет'],
                ['a','flat','—','—','устойчиво']]
        html = threshold_summary(rows,0)
        self.assertIn('a / wide</td><td>b / wide',html)
        self.assertIn('a / flat',html)
        self.assertNotIn('② Качество',html)
        wall = threshold_summary([['a','b','—','разный размер','нет'],
                                  ['a','c','—','по точке','нет']],48)
        self.assertIn('② Качество за 48 с</td><td>1</td>',wall)
        self.assertIn('a / c',wall)
        self.assertNotIn('a / b',wall)

    def test_full(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            expected = roster('a_layer_norm')
            for label in sorted({v[0] for v in expected.values()}):
                for lr in (.0015,.003):
                    training(root,f'{label}_197_{lr}',label,197,0,lr)
            for lr in (.0015,.003):
                training(root,f'extra_197_{lr}','a_layer_norm',197,0,lr)
            entries = [training(root,name,*spec,.003) for name,spec in expected.items()]
            plan = dict(manifest_sha256=SEALED,data_sha256=SOURCE,runs=entries)
            freeze = root/'freeze.json'
            freeze.write_text(json.dumps(plan))
            digest = sha(freeze.read_bytes())
            checked = preflight(root,freeze,digest)[1]
            self.assertEqual(verified_counts(checked),({'d256_tokens':84,'d256_wall':42,'d384_tokens':12},178))
            checked.pop('large_wide_101')
            with self.assertRaisesRegex(ValueError,'budget counts'):
                verified_counts(checked)
            archive = root/'archive.json'
            hashes = {p.parent.name:sha(p.read_bytes()) for p in root.glob('*/metrics.jsonl')
                      if not p.parent.name.startswith('extra_')}
            self.assertEqual(len(hashes),178)
            archive.write_text(json.dumps(hashes))
            self.assertEqual(len(preflight(root,freeze,digest,archive)[1]),138)
            design = root/'plan_hashes.json'
            pins = plan_hashes(entries)
            self.assertEqual(pins['ids'],sha((json.dumps(list(expected),indent=2)+'\n').encode()))
            for changed in (plan_hashes(entries[::-1]),dict(pins,configs='0'*64)):
                design.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,'pre-freeze plan mismatch'):
                    preflight(root,freeze,digest,archive)
            design.write_text(json.dumps(pins))
            previous = root/'checkpoint_hashes.json'
            first = entries[0]
            previous.write_text(json.dumps({first['name']:first['checkpoint_sha256']}))
            self.assertEqual(len(preflight(root,freeze,digest,archive)[1]),138)
            for name in (first['name'],'absent'):
                previous.write_text(json.dumps({name:entries[1]['checkpoint_sha256']}))
                with self.assertRaisesRegex(ValueError,'historical checkpoint mismatch'):
                    preflight(root,freeze,digest,archive)
            previous.unlink()
            for key in ('hier_both_101','large_wide_197_0.003'):
                archive.write_text(json.dumps(dict(hashes,**{key:'0'*64})))
                with self.assertRaisesRegex(ValueError,'training journal hash '+key):
                    preflight(root,freeze,digest,archive)
            extra = training(root,'large_c_fixed_197_0.003','large_c_fixed',197,0,.003)
            with self.assertRaisesRegex(ValueError,'unexpected or missing tuning'):
                preflight(root,freeze,digest)
            (root/extra['name']/'metrics.jsonl').unlink()
            original = entries[1]['checkpoint_sha256']
            entries[1]['checkpoint_sha256'] = entries[0]['checkpoint_sha256']
            freeze.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'duplicate checkpoint hash'):
                preflight(root,freeze,sha(freeze.read_bytes()))
            entries[1]['checkpoint_sha256'] = original
            freeze.write_text(json.dumps(plan))
            snapshot = root/entries[0]['name']/'restored.json'
            snapshot.write_text(json.dumps(dict(name=entries[0]['name'], checkpoint_sha256=original)))
            with self.assertRaisesRegex(ValueError, 'restored checkpoint differs'):
                preflight(root,freeze,digest)
            snapshot.unlink()
            manifest = dict(docs=scores(670806,4.,128)['docs'])
            with self.assertRaisesRegex(ValueError,'missing or unexpected'):
                campaign(root,manifest,freeze,digest)
            for entry in entries:
                path = root/entry['name']/'sealed.jsonl'
                row = dict(event='sealed',manifest_sha256=SEALED,freeze_sha256=digest,
                           **entry,**scores(670806,4.,128))
                path.write_text(json.dumps(row))
            scored = campaign(root,manifest,freeze,digest)
            data, errors = runs(root)
            self.assertFalse(errors)
            self.assertIn('42 запуска за 48 секунд',main_dev(data))
            self.assertIn('в 42 из 42',main_dev(data))
            partial = data.copy()
            partial['extra_wall_tied_101'] = partial.pop('wall_tied_101')
            self.assertNotIn('42 запуска за 48 секунд',main_dev(partial))
            self.assertEqual(main_test(data,None),'')
            brief = main_test(data,scored)
            self.assertEqual(brief.count('<td>4 096 шагов</td>'),5)
            self.assertEqual(brief.count('<td>48 секунд</td>'),5)
            self.assertEqual(brief.count('<td>+0.000</td>'),10)
            missing = scored.copy()
            missing.pop('wall_tied_101')
            with self.assertRaisesRegex(ValueError,'incomplete sealed campaign'):
                main_test(data,missing)
            with self.assertRaisesRegex(ValueError,'incomplete sealed control pairs'):
                main_test(data,dict(missing,other=dict(scored['wall_tied_101'],seed=999)))
            html = sealed_section(data,scored,digest)
            self.assertIn('54.598',html)
            self.assertEqual(html.count('Итоги по порогам'),3)
            self.assertIn('Разведочная серия',html)
            self.assertIn('48 с обучения',html)
            self.assertNotIn('Вне сопоставленных',html)
            self.assertNotIn('54.598',sealed_section(data,None,None))
            row['checkpoint_sha256']='0'*64
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'frozen fields changed'):
                campaign(root,manifest,freeze,digest)
            entries.pop()
            freeze.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'wrong hash'):
                preflight(root,freeze,digest)
            with self.assertRaisesRegex(ValueError,'roster mismatch'):
                preflight(root,freeze,sha(freeze.read_bytes()))
