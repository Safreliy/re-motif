import unittest

if __package__:
    from .telemetry import integrate, queue, START, phases, verify_prefixes, recovery, LAST_SAMPLE, category
else:
    from telemetry import integrate, queue, START, phases, verify_prefixes, recovery, LAST_SAMPLE, category


class Accounting(unittest.TestCase):
    def test_extra_and_pilot_phases(self):
        for name,phase in [('kv_pilot_bf16','kv_pilot'),('kv_c_slow_packed_101_bfloat16_b1_r0','kv'),
                           ('extra_combo_197_0.003','reserve_lr'),('extra_combo_139','reserve'),
                           ('extra_c_replay_113','reserve'),('extra_wall_c_fixed_101','extra_wall'),
                           ('large_narrow_197_0.003','large_lr'),('narrow_197_0.003','lr')]:
            self.assertEqual(category(name),phase)

    def test_gap(self):
        result = integrate([(0,0,10,100,40),(2,100,11,200,50),(8,0,5,0,30)])
        self.assertEqual(result['covered'],2)
        self.assertEqual(result['busy'],1)
        self.assertAlmostEqual(result['energy'],300/3600)
        with self.assertRaises(ValueError):
            integrate([(0,0,10,100,40)]*2)

    def test_queue(self):
        events = [(START,'start','a'),(START+2,'end','a',1),
                  (START+3,'start','b'),(START+9,'end','b',0),(START+10,'start','c')]
        result = queue(events)
        self.assertEqual((result['seconds'],result['lost'],result['pending']),(6,2,True))
        with self.assertRaises(ValueError):
            queue(events+[(START+11,'start','d')])

    def test_clip(self):
        samples = [(START,0,10,100,40),(START+4,100,10,300,40),(START+10,70,10,200,40)]
        events = [(START+1,'start','a_101'),(START+3,'end','a_101',0),
                  (START+3,'start','wall_a_101'),(START+9,'end','wall_a_101',0)]
        groups = phases(samples,events)
        self.assertAlmostEqual(groups['main']['energy'],400/3600)
        self.assertAlmostEqual(groups['main']['busy'],1)
        self.assertEqual(groups['wall']['covered'],1)
        self.assertAlmostEqual(groups['wall']['busy'],.875)

    def test_reconcile(self):
        samples = [(START+i,50,11,180,40) for i in (2,5,8,16,18)]
        events = [(START,'start','initial'),(START+1,'end','initial',1),
                  (START+3,'start','retry'),(START+4,'end','retry',1),
                  (START+5,'start','wall_a_101'),(START+9,'end','wall_a_101',0),
                  (START+14,'start','b_101')]
        groups = phases(samples,events)
        self.assertEqual(groups['failed']['jobs'],2)
        self.assertEqual(groups['failed']['covered'],1)
        self.assertEqual(groups['outside']['covered'],2)
        self.assertEqual(groups['wall']['covered'],3)
        self.assertEqual(groups['pending']['covered'],2)
        self.assertEqual(groups['pending']['wall'],4)
        self.assertAlmostEqual(sum(g['energy'] for g in groups.values()),.4)
        self.assertAlmostEqual(sum(g['busy'] for g in groups.values()),4)

    def test_prefix(self):
        import tempfile, hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            record = {'events':(3,hashlib.sha256(b'abc').hexdigest())}
            (root/'events').write_bytes(b'abcdef')
            verify_prefixes(root,record)
            for changed in (b'ab',b'Abcdef'):
                (root/'events').write_bytes(changed)
                with self.assertRaisesRegex(ValueError,'prefix changed'):
                    verify_prefixes(root,record)

    def test_reconnect_coverage(self):
        from datetime import datetime, timezone
        import tempfile, json
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder, patch(recovery.__module__+'.verify_prefixes'):
            root = Path(folder)
            (root/'two_stage_151').mkdir()
            (root/'two_stage_151/metrics.jsonl').touch()
            t = LAST_SAMPLE
            samples = [(t+i,50,100,360,60) for i in (0,2,12,14,16)]
            events = [(t+2,'end','a',0),(t+3,'boot',0),(t+14,'end','b',1),
                      (t+16,'end','c',0)]
            self.assertIn('не подтверждено',recovery(root,samples,events))
            stamp = datetime.fromtimestamp(t+15,timezone.utc)
            (root/'reconnected.json').write_text(json.dumps(dict(utc=stamp.isoformat())))
            self.assertIn('пока не охватывает',recovery(root,samples[:-1],events))
            html = recovery(root,samples,events)
            for text in ('покрывают 4.0 с','равен 10.00 с','за период — 1','сбоев — 1','очереди — 1','покрыто 5.000 с','равен 2.50 с','0.50 Вт·ч'):
                self.assertIn(text,html)
