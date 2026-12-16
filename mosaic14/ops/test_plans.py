import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

import install_plan


class InstallTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir,os.getcwd())
        os.chdir(tmp.name)

    def submit(self,names,changed=False):
        with zipfile.ZipFile('plan.zip','w') as z:
            jobs={}
            for key in names:
                rel=f'cfg/{key}.json'
                jobs[key]=['src/train.py','--config',rel]
                z.writestr(rel,json.dumps(dict(seed=197+int(changed))))
            z.writestr('jobs.json',json.dumps(jobs))
        install_plan.install('plan.zip')

    def test_order_and_immutable_config(self):
        self.submit(['a'])
        self.submit(['a','b'])
        before=Path('jobs.json').read_bytes()
        for ids,changed in [(['a'],False),(['b','a'],False),(['a','b'],True),(['a','b','../d'],False)]:
            with self.assertRaises(ValueError):
                self.submit(ids,changed)
            self.assertEqual(before,Path('jobs.json').read_bytes())
        self.assertEqual(json.loads(Path('cfg/a.json').read_text()),dict(seed=197))

    def test_actual_plan(self):
        root=Path(__file__).resolve().parent/'plans'
        jobs=json.loads((root/'jobs.json').read_text())
        for name,args in jobs.items():
            if '--config' not in args:
                continue
            rel=args[args.index('--config')+1]
            cfg=json.loads((root/rel).read_text())
            self.assertEqual(rel,'cfg/'+name+'.json')
            self.assertEqual(args[args.index('--out')+1],'raw/'+name)
            self.assertEqual(cfg['batch']*cfg.get('seq',cfg['model'].get('seq',256)),8192)
            if cfg.get('wall_s'):
                self.assertNotIn('evolution',cfg)
                self.assertEqual('src/wall_train.py',args[0])


if __name__ == '__main__':
    unittest.main()
