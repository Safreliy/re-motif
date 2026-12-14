"""Synthetic checks on development IDs. Run with python -m unittest."""
import base64
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import ids, load_tasks, orders
from .raw import compare, compact, compressed, file_sha, independent, query, sha, proposal_digest
from .stats import effects, method_summary, intervals, MAIN


def synthetic(n=3, count=3):
    """Effects fixed by construction. Last position improves old accuracy by 1."""
    result = {}
    z = np.zeros((n, count, 8))
    for method in MAIN:
        experience = z.copy()
        if method.endswith('C'):
            experience[:, :, 1:] = 1
        phi = int(method.startswith('N'))
        probe = 35 + 3*experience + z
        adapt = 40 + 2*phi + (1 + phi*4)*experience + z
        matrix = np.full(z.shape+(8,), np.nan)
        for i in range(8):
            matrix[:, :, i, :i+1] = adapt[:, :, :i+1]
        if method.endswith('C'):
            matrix[:, :, -1, :-1] += 1
        result[method] = dict(probe=probe, adapt=adapt, matrix=matrix)
    return result


class TestPairTime(unittest.TestCase):
    def test_different_grids_and_joint_exclusion(self):
        from .pairtime import compare
        a = dict(times=np.array([[1.,3.,6.],[3.,4.,5.],[1.,2.,3.]]),
                 curves=np.array([[10,12,15],[20,21,22],[30,33,31]]))
        b = dict(times=np.array([[1.,4.],[1.,2.],[2.,5.]]),
                 curves=np.array([[5,9],[8,12],[20,25]]))
        r = compare((a,[0,30,60]),(b,[0,90]))
        self.assertEqual(r['matched'],2)
        self.assertEqual(r['NC']['steps_hist'],{30:1,60:1})
        self.assertEqual(r['other']['steps_hist'],{90:1,0:1})
        self.assertEqual(r['seconds_gap'],0)
        self.assertEqual(r['abs_seconds_gap'],1)
        self.assertEqual(r['difference_pp'],7)
        self.assertEqual(r['budget'],3.5)
        b['times'][:,0]=0
        a['times'][:,0]=10
        with self.assertRaisesRegex(ValueError,'invalid time order'):
            compare((a,[0,30,60]),(b,[0,90]))


class TestReceipts(unittest.TestCase):
    def test_overlap(self):
        from .receipts import receipt
        plans = {'m20s00': {'example': dict(task='c12', history=[], steps=[0,1], count=8)}}
        hashes = {}
        digest = {f'm20s00{x}.jsonl.gz': sha(x.encode()) for x in ('classes','scores')}
        data = dict(inputs_sha256=digest, plans=1, mismatches=0,
                    scores=dict(models=1,current_logits=1000,retention_logits=0,candidates=8,
                                selected=1,births=1),
                    classes=dict(models=1,checkpoint_predictions=1000,correct=450))
        receipt(data,plans,hashes,'check')
        receipt(data,plans,hashes,'all')
        with self.assertRaisesRegex(ValueError, 'wrong plan set'):
            receipt(data,plans,hashes,'primary')
        with self.assertRaisesRegex(ValueError, 'schedule totals'):
            receipt(dict(data,scores=dict(data['scores'],models=2)),plans,hashes,'all')
        digest['m20s00classes.jsonl.gz'] = sha(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed artifact'):
            receipt(data,plans,hashes,'all')

    def test_inconsistent_matrix(self):
        from .receipts import panel
        scores = synthetic()
        table = dict(effects=effects(scores, orders()[:3], repeats=100),
                     methods={k: method_summary(v) for k,v in scores.items()})
        panel(table,False)
        table['methods']['NR']['matrix'][1][1] += 0.2
        with self.assertRaisesRegex(ValueError, 'inconsistent summary'):
            panel(table,False)


class TestStats(unittest.TestCase):
    def test_primary(self):
        scores = synthetic()
        summary = effects(scores, orders()[:3], repeats=1025)
        for k, v in dict(inner=4, transfer_probe=3, transfer=3, interaction=4,
                         forget_LC=-1, forget_NC=-1).items():
            row = summary[k]
            self.assertEqual(row['mean'], v)
            for key in ('ci95', 'adjusted', 'chain95'):
                self.assertEqual(row[key], [v, v])
        self.assertIsNone(summary['transfer']['by_position'][0])
        s = method_summary(scores['NC'])
        self.assertEqual(s['bwt'], 1)
        self.assertIsNone(s['matrix'][0][1])
        self.assertAlmostEqual(s['final'], s['adapt']+7/8)
        json.dumps([s, summary], allow_nan=False)
        scores['LC']['probe'][1, 2, 0] += 1
        with self.assertRaisesRegex(ValueError, 'T1'):
            effects(scores, orders()[:3])

    def test_one_seed_and_permutation(self):
        val = np.array([[[[0.], [10.]]]])
        lower = np.array([[True, True]])
        ci, adj, chain = intervals(val, np.array([[1, 0]]), lower, 500)
        self.assertEqual(ci.tolist(), [[0, 10]])
        self.assertEqual(chain.tolist(), [[5, 5]])
        self.assertEqual(adj.tolist(), [[0, 10]])
        with self.assertRaisesRegex(ValueError, 'permutation'):
            intervals(val, np.array([[1, 1]]), lower, 100)

    def test_rare_crossing(self):
        # Each task individually has the opposite sign to the other one.
        v = np.array([[[[0.], [5.]], [[0.], [-5.]]]])
        m = np.array([[False, True]]*2)
        ci, adj, chains = intervals(v, np.array([[0, 1], [1, 0]]), m, 500)
        self.assertEqual(ci.tolist(), [[-5, 5]])
        self.assertTrue(np.isfinite(adj).all() and np.isfinite(chains).all())


class TestRaw(unittest.TestCase):
    def test_raw(self):
        tasks = load_tasks('docs/mosaic5/splits.json')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/'one.json'
            support = ids(tasks, 'c11', 20, 1)
            row = dict(name='one', phase='hold', method='growth', inner='silu',
                       mode='cum', order=0, pos=2, task='c11', seed=1, k=20,
                       parent='source', parent_sha='-', pt_sha='-',
                       support_sha=sha(compact(support).encode()),
                       steps=[0, 120], times=[.3, 1.5], bytes=2048,
                       seconds=2, probe=40, batch=64, accuracy=[20, 100],
                       matrix=dict(c10=20, c11=100))
            idx, y = query(tasks, 'c11', 'hold', None)
            old_idx, old_y = query(tasks, 'c10', 'hold', None)
            zero = np.zeros((750, 5), dtype='f')
            perfect = np.eye(5, dtype='f')[y]
            payload = dict(ids=idx, labels=y, support_id=np.concatenate(support),
                           ids_c10=old_idx, labels_c10=old_y, logits_c10=zero,
                           logits=np.stack([zero, perfect]))
            def save():
                np.savez(path.with_suffix('.npz'), **payload)
                row['npz_sha'] = file_sha(path.with_suffix('.npz'))
                path.write_text(compact(row))
            save()
            classes = []
            got = independent(path, root, tasks, 'hold', classes=classes)
            self.assertEqual(sha(base64.b64decode(classes[0])), got['predictions']['c11'])
            for code in ['a', 'b']:
                with compressed(root / code) as stream:
                    stream.write(compact(['one', classes[0]]).encode('ascii'))
            self.assertEqual(file_sha(root / 'a'), file_sha(root / 'b'))
            with gzip.open(root / 'b') as fh:
                self.assertEqual(json.load(fh), ['one', classes[0]])
            compare(root, got)
            row['accuracy'][0] = 15
            save()
            got = independent(path, root, tasks, 'hold')
            with self.assertRaisesRegex(ValueError, 'curve differs'):
                compare(root, got)
            for field in ('ids', 'ids_c10', 'support_id', 'labels'):
                payload[field][0] += 1
                save()
                with self.assertRaisesRegex(ValueError, 'wrong '+field):
                    independent(path, root, tasks, 'hold')
                payload[field][0] -= 1
            payload['logits'][0, 0, 0] = np.nan
            save()
            with self.assertRaisesRegex(ValueError, 'invalid logits'):
                independent(path, root, tasks, 'hold')

    def test_unique(self):
        p = dict(positions=[2, 1], definition=dict(kind='Q', left=17, right=5))
        q = dict(positions=[1, 2], definition=dict(kind='Q', left=17, right=5, born='new'))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            proposal_digest(dict(choice=-1, proposals=[p, q]))
        q['definition']['right'] = 4
        self.assertEqual(len(proposal_digest(dict(choice=-1, proposals=[p, q]))), 64)

    def test_split(self):
        tasks = load_tasks('docs/mosaic5/splits.json')
        for seed in (0, 2, 3, 31):
            fit, hold = [ids(tasks, 'c11', 20, seed, p) for p in ('fit', 'select')]
            full = [a+b for a, b in zip(fit, hold)]
            self.assertEqual(full, ids(tasks, 'c11', 20, seed))
            self.assertTrue(set(np.ravel(full)).isdisjoint(np.ravel(tasks['c11']['confirm'])))
        with self.assertRaises(ValueError):
            ids(tasks, 'c00', 20, 0)
        with self.assertRaises(ValueError):
            ids(tasks, 'c11', 20, -1)


def fixture(phase='hold', n=2, norders=2):
    """Synthetic, complete panel. Never reads official query data."""
    from . import orders
    rows = []
    sequences = orders(phase != 'test')[:norders]
    for s in range(n):
        for m in MAIN:
            for o in ([-1] if m[1] == 'R' else range(len(sequences))):
                seq = sequences[max(0, o)]+(['c10all'] if phase == 'test' else [])
                parent = f'source_{s}_{m[0]}'
                for j, t in enumerate(seq):
                    prev = [] if o < 0 or t == 'c10all' else seq[:j]
                    name = f'{s}/{m}_{o}_{t}'
                    code = sha(f'{t}/{s}'.encode())
                    score = 39 + (m[0] == 'N') + 3*(o >= 0 and j > 0)
                    matrix = {u: 38 for u in prev}
                    matrix[t] = score
                    row = dict(name=name, seed=s, phase=phase, k=20, recipe=0,
                               method='growth', task=t, pos=1 if o < 0 else j+1,
                               order=o, mode='reset' if o < 0 else 'cum',
                               inner='identity' if m[0] == 'L' else 'silu',
                               parent=parent, parent_sha=sha(parent.encode()), pt_sha=sha(name.encode()),
                               head_sha=code, batch_sha=code, aug_sha=code, support_sha=code,
                               n_candidates=8, proposals_sha=code, choice=-1, bytes=100,
                               steps=[0, 60, 120], times=[.1, .2, .3+.05*(m[0] == 'N')],
                               batch=64, probe=40, predictions={t: code},
                               accuracy=[30, score-1, score], matrix=matrix)
                    rows.append(row)
                    if o >= 0:
                        parent = name
    return rows


class TestPanel(unittest.TestCase):
    def test_cost_and_chain(self):
        from .panel import summarize
        rows = fixture('test', 3, 3)
        result = summarize(rows, [0, 1, 2], [0, 1, 2], external=True, repeats=500)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['c10all']['effects']['transfer']['mean'], 3)
        table = result['c100']
        self.assertEqual(table['effects']['transfer']['mean'], 3)
        self.assertEqual(table['methods']['NR']['bytes_position'][-1], 800)
        self.assertEqual(table['methods']['LR']['forget'], 0)
        self.assertEqual(table['methods']['NC']['equal_time']['steps'], 60)
        self.assertEqual(table['methods']['LR']['equal_time']['steps'], 120)
        self.assertEqual(table['methods']['LR']['thresholds']['40']['fraction'], 0)
        self.assertEqual(table['methods']['NR']['thresholds']['40']['fraction'], 1)
        self.assertIsNone(table['methods']['LC']['thresholds']['50']['mean_step_hit'])

    def test_wrong_pairs(self):
        from .panel import validation
        rows = fixture()
        self.assertEqual(validation(rows)[0]['jobs'], len(rows))
        for key, val, reason in (
                ('parent_sha', '0'*64, 'broken chain'),
                ('head_sha', '0'*64, 'head_sha'),
                ('batch_sha', '0'*64, 'batch_sha'),
                ('aug_sha', '0'*64, 'aug_sha'),
                ('n_candidates', 7, 'n_candidates'),
                ('bytes', 3*1024**2, 'memory cap')):
            with self.assertRaisesRegex(ValueError, reason):
                validation(rows[:-1]+[{**rows[-1], key: val}])
        with self.assertRaisesRegex(ValueError, 'missing'):
            validation(rows[:-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            validation(rows+[rows[0]])


class TestRank(unittest.TestCase):
    def test_preference(self):
        from .rank import ranking
        entries = [dict(index=i, label=label, average=acc, forgetting=f, seconds=sec)
                   for i, (label, acc, f, sec) in enumerate([
                       ('original', 61, 2, .6),
                       ('outside', 60.49, -1, .2),
                       ('near', 60.5, 1, .9),
                       ('fast', 60.6, 1, .8),
                       ('tie', 60.7, 1, .8)])]
        self.assertEqual(ranking(entries), ['fast', 'tie', 'near', 'original', 'outside'])
        self.assertEqual(ranking([]), [])


class TestFreeze(unittest.TestCase):
    def test_panel_mutations(self):
        from .freeze import check_panel
        rows = []
        for r in fixture('test', n=1, norders=3):
            keys = ('name', 'parent', 'mode', 'order', 'pos', 'task', 'inner',
                    'k', 'seed', 'phase', 'method', 'steps', 'probe', 'batch')
            history = orders()[r['order']][:r['pos']-1] if r['mode'] == 'cum' else []
            rows.append(dict({key: r[key] for key in keys}, history=history, count=8))
        args = [0, 1, 2]
        sources = check_panel(rows, args)
        self.assertEqual(len(sources), 2)
        for key, value, reason in [('history', [], 'history'),
                                   ('parent', 'wrong', 'preceding'),
                                   ('steps', [0, 60, 310], 'configuration'),
                                   ('count', 9, 'configuration')]:
            with self.assertRaisesRegex(ValueError, reason):
                check_panel(rows[:-1]+[{**rows[-1], key: value}], args)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            check_panel(rows[:-1], args)
        with self.assertRaisesRegex(ValueError, 'different|differs'):
            check_panel([{**rows[0], 'parent': 'another'}]+rows[1:], args)


class TestOfficial(unittest.TestCase):
    def test_report(self):
        from .official import report
        tasks = load_tasks('docs/mosaic5/splits.json')
        rows = fixture('test', n=3, norders=3)
        for r in rows:
            r['support_sha'] = sha(compact(ids(tasks, r['task'], 20, r['seed'])).encode())
        out = report(rows, tasks, 3, 0, 3, repeats=500)
        self.assertEqual(out['jobs'], 216)
        self.assertTrue(out['decisions']['contrasts']['transfer']['effect'])
        self.assertFalse(out['decisions']['contrasts']['inner']['effect'])
        table = out['c100']['20']
        self.assertEqual(table['effects']['transfer']['last_two'], 3)
        self.assertEqual(len(table['effects']['transfer']['by_task']), 8)
        from .sensitivity import sensitivity
        info = sensitivity(table)['transfer']
        self.assertEqual(info['omit_seed_range'], [3, 3])
        self.assertEqual(info['omit_task_range'], [3, 3])
        self.assertEqual(info['seed_sign_counts'], [0, 0, 3])
        json.dumps(out, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'missing K'):
            report(rows, tasks, 3, 3, 3, repeats=100)
        with self.assertRaisesRegex(ValueError, 'duplicate official'):
            report(rows+rows[:1], tasks, 3, 0, 3)


class TestClasses(unittest.TestCase):
    def test_label_order(self):
        from .classes import verify
        pred = np.zeros((2, 5, 150), dtype='uint8')
        pred[1] = np.arange(5)[:, None]
        streams = [['a01/test', base64.b64encode(pred.tobytes())]]
        rows = [dict(name='a01/test', phase='hold', task='c11', steps=[0, 120],
                     matrix={'c11': 100}, accuracy=[20., 100.],
                     predictions={'c11': sha(pred.tobytes())})]
        self.assertEqual(verify(rows, streams, phase='hold')['correct'], 900)
        with self.assertRaisesRegex(ValueError, 'missing'):
            verify(rows, [], phase='hold')
        with self.assertRaisesRegex(ValueError, 'unknown or repeated'):
            verify(rows, streams*2, phase='hold')
        rows[0]['accuracy'][0] = 30
        with self.assertRaisesRegex(ValueError, 'accuracy'):
            verify(rows, streams, phase='hold')


class TestDecomposition(unittest.TestCase):
    def test_replay(self):
        from .decompose import decompose
        rows = fixture('test', 2, 2)
        replay = []
        for row in rows:
            row['npz_sha'] = '1'*64
            if 2 <= row['pos'] <= 8:
                arr = np.tile((np.arange(5)[:, None]+1) % 5, (3, 1, 100)).astype('uint8')
                for i, acc in enumerate((30, 27, 28)):
                    arr[i, :, :acc] = np.arange(5)[:, None]
                replay.append(dict(row, predictions=arr.tobytes().hex(), original=30,
                                   fixed=27, refit=28, inherited_sites=2))
        out = decompose(rows, replay, [0, 1], [0, 1], repeats=200)
        self.assertEqual(out['effects']['routes_mean']['mean'], 2)
        self.assertEqual(out['effects']['shared_N']['mean'], -2)
        self.assertEqual(out['effects']['transfer_mean']['mean'], 0)
        replay[0]['inherited_sites'] = 0
        with self.assertRaisesRegex(ValueError, 'no-op'):
            decompose(rows, replay, [0, 1], [0, 1], repeats=200)


class TestControls(unittest.TestCase):
    def panel(self, depth):
        from .controls import methods
        rows = []
        for name, (method, inner, mode) in methods(depth).items():
            for r in fixture('test', 1, 3):
                if r['inner'] != 'identity' or r['mode'] != ('cum' if mode == 'C' else 'reset'):
                    continue
                parent = inner if r['pos'] == 1 else method+inner+r['parent']
                r.update(inner=inner, method=method, parent=parent, parent_sha=sha(parent.encode()),
                         name=method+inner+r['name'])
                r['pt_sha'] = sha(r['name'].encode())
                if method not in ('growth', 'nogrowth'):
                    r.update(n_candidates=0)
                if method == 'cnn':
                    r.update(batch120_sha=r['batch_sha'], aug120_sha=r['aug_sha'],
                             probe=0, steps=[0, 120, 400])
                rows.append(r)
        return rows

    def test_time_budget(self):
        from .controls import verify, build
        seqs = orders()[:3]
        for depth in (True, False):
            rows = self.panel(depth)
            index = verify(rows, seqs, [0], depth=depth)
            result = build(index, [0], seqs, repeats=100, depth=depth)
            json.dumps(result, allow_nan=False)
            self.assertEqual(len(result['methods']), 6 if depth else 13)
            if not depth:
                self.assertEqual(result['transfers']['growth_effect_N_probe']['mean'], 0)
                self.assertEqual(result['methods']['cnn']['forget'], 0)
                rows[-1]['batch120_sha'] = 'a'*64
                with self.assertRaisesRegex(ValueError, 'prefix'):
                    verify(rows, seqs, [0])


class TestCounter(unittest.TestCase):
    def test_counter(self):
        from .counter import comparisons
        rows = fixture('test', 1, 2)
        ext = []
        for r in rows:
            if r['pos'] > 1:
                ext.append(dict(r, name='w/'+r['name'], method='longer', mode='reset',
                                counter_pos=r['pos'], counter_order=r['order'], pos=1, order=-1,
                                parent=f"ws00/{r['inner']}0_{r['pos']-1}"))
        for external in (False, True):
            info = comparisons(rows+ext, [0], [0, 1], external=external, repeats=100)
            self.assertEqual(info['effects']['mean_adapt_cum_minus_longer']['mean'], 0)
            self.assertEqual(info['effects']['mean_adapt_longer_minus_reset']['mean'], 3)
        ext[0]['counter_pos'] += 1
        with self.assertRaisesRegex(ValueError, 'step count'):
            comparisons(rows+ext, [0], [0, 1], repeats=100)


class TestCoverage(unittest.TestCase):
    def test_missing_row_impact(self):
        from .coverage import verify
        rows = fixture('test', n=1, norders=2)
        jobs = {}
        for r in rows:
            r['support_sha'] = 'A'
            history = orders()[r['order']][:r['pos']-1] if r['mode'] == 'cum' else []
            r['predictions'] = {t: 'B' for t in r['matrix']}
            jobs[r['name']] = dict(name=r['name'], task=r['task'], k=20, history=history,
                                   count=8, seed=0, parent=r['parent'], steps=r['steps'])
        support = lambda *key: 'A'
        self.assertEqual(verify(jobs, rows, support)['retention_logits'], 2*2*28*500)
        with self.assertRaisesRegex(ValueError, 'job coverage'):
            verify(jobs, rows[:-1], support)
        rows[-1]['accuracy'][0] = 11.12345
        with self.assertRaisesRegex(ValueError, 'impossible'):
            verify(jobs, rows, support)
