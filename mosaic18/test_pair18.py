import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from .pair18 import metadata
from .summarize18 import collect


class TestPairBench(unittest.TestCase):
    def test_sha(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = b'fixture'
            weight = root/'weights.pt'
            weight.write_bytes(data)
            record = dict(sha256=hashlib.sha256(data).hexdigest(),seed=1,
                          variant='narrow',files={'train.bin':'x'})
            (root/'result.json').write_text(json.dumps(record))
            self.assertEqual(metadata(root)['sha256'],record['sha256'])
            weight.write_bytes(data+b'!')
            with self.assertRaises(ValueError):
                metadata(root)

    def test_groups(self):
        rows = []
        for mode in ('ordinary','det_eager','det_graph'):
            for block,v in enumerate(('narrow','bank','bank','narrow')):
                rows.append(dict(path=mode,mode='train',batch=1,graph=mode=='det_graph',
                                 views=False,block=block,variant=v,ms=[2,3],median_ms=2.5,
                                 peak_bytes=1,prepare_s=0.))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'db_pair.txt'
            f.write_text('\n'.join(map(json.dumps,rows)))
            _,table = collect(f)
            self.assertEqual(len(table),6)
            self.assertTrue(all(r['tok_s']==204800 for r in table))

    def test_pairs_and_block_gap(self):
        from .summarize18 import paired, spread
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'db_pair.txt'
            for i,seed in enumerate((180711,180712,180713)):
                a,b = [dict(seed=seed,variant=v) for v in ('narrow','bank')]
                rows = [dict(before=[a,b])]
                for block,meta in enumerate([a,b,b,a]):
                    ms = (1,3+i,3+i,2)[block]
                    rows.append(dict(**meta,block=block,path='ordinary',mode='train',
                                     batch=16,ms=[ms],median_ms=ms))
                rows.append(dict(after=[a,b],unchanged=True))
                f.write_text('\n'.join(map(json.dumps,rows)))
                results.extend(paired(f))
        self.assertEqual(results[0]['latency_pct'],100)
        self.assertEqual(results[0]['dense_block_gap_pct'],200/3)
        self.assertEqual(results[0]['bank_block_gap_pct'],0)
        self.assertFalse(list(spread(results[:2])))
        summary, = spread(results)
        self.assertEqual(summary['bank_ms_median'],4)
        self.assertEqual(summary['bank_ms_max'],5)
