import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
import zipfile

import priority as p

HERE=Path(__file__).resolve().parent


class Priority(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,os.getcwd())
        os.chdir(tmp.name)
        p.RAW.mkdir()
        Path('cfg').mkdir()
        jobs=json.loads((HERE/'plans/jobs.json').read_text())
        self.ids=list(jobs)[:272]
        self.jobs={k:jobs[k] for k in self.ids}
        self.jobs['select_scale']=['ops/priority.py','select']
        p.replace(p.PLAN,self.jobs)

    def test_order(self):
        p.defer()
        runpy.run_path(str(HERE/'snapshot.py'))
        with zipfile.ZipFile('snap.zip') as f:
            self.assertFalse(any(n.endswith('.rc') for n in f.namelist()))
        def selector(_,n):
            cfg=json.loads((HERE/f'plans/cfg/{n}_197_0.0015.json').read_text())
            return dict(config=cfg,lr=.0015)
        p.schedule(selector)
        jobs=json.loads(p.PLAN.read_text())
        def pending():
            return [n for n in list(jobs)[201:] if not (p.RAW/(n+'.rc')).exists()]
        self.assertEqual(pending(),['select_scale']+[n+'_101' for n in p.NAMES]+
                         [n+'_113' for n in p.NAMES[::-1]]+['release_benchmarks'])
        for name in pending():
            (p.RAW/(name+'.rc')).write_text('0')
        p.release()
        self.assertEqual(pending(),self.ids[201:])

    def test_no_replacing_results(self):
        slot=p.RAW/(self.ids[-1]+'.rc')
        slot.write_text('1')
        with self.assertRaises(ValueError):
            p.defer()
        self.assertEqual(slot.read_text(),'1')


if __name__=='__main__':
    unittest.main()
