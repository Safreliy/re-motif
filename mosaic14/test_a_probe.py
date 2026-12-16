import json
from pathlib import Path
import tempfile
import unittest

import torch
from a_smoke import dataset
from a_probe import digest, run
from train import run as train_run


class TestProbe(unittest.TestCase):
    def test_roundtrip(self):
        for norm in ('rms','layer'):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dataset(root)
                cfg = dict(model=dict(kind='hier',d=32,hidden=96,seq=16,vocab=128,
                                      stage_scale='dense',stage_skip=True,stage_norm=norm),
                           seed=101,batch=2,device='cpu',lr=.0015,steps=3)
                train_run(cfg,root,root/'run')
                saved = root/'run'/'last.pt'
                before = digest(saved)
                result = run(saved,root,'cpu')
                self.assertEqual(before,digest(saved))
                self.assertEqual(before,result['checkpoint_sha256'])
                self.assertEqual(result['depth']['doc_ids'],[0,1])
                for row in result['depth']['layers']:
                    self.assertTrue(0<=row['mean_energy_fraction']<=1)
                    self.assertGreater(row['grad_a'],0)
                rows = result['rows']
                log = (saved.parent/'metrics.jsonl').read_text().splitlines()
                dev = [r for r in map(json.loads,log) if r['event']=='dev'][-1]
                self.assertEqual(rows['original']['docs'],dev['docs'])
                for key in ('swap_norm','remove_skip'):
                    self.assertNotEqual(rows[key]['ppl'],dev['ppl'])
                (root/'data.json').write_text('{}')
                with self.assertRaises(ValueError):
                    run(saved,root,'cpu')


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
