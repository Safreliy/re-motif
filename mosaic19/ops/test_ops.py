"""Local stdlib checks. Never connect to SSH or read real weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parent

class TestOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)/'scratch'
            directory.mkdir()
            for module in ('pilot.py','later.py'):
                subprocess.run([sys.executable,str(ROOT/module)],cwd=tmp,check=True)
            cls.jobs={file.stem:json.loads(file.read_text()) for file in directory.glob('*.job')}

    def test_dependencies(self):
        seen={'008'} # the historical early capture
        remaining=set(self.jobs)
        while remaining:
            done=set()
            for key in remaining:
                needs=self.jobs[key]['requires']
                if not isinstance(needs,list): needs=[needs] if needs else []
                if all(str(dep) in seen for dep in needs):
                    done.add(key)
            self.assertTrue(done,sorted(remaining))
            remaining-=done
            seen.update(done)

    def test_modules_and_paths(self):
        for key,job in self.jobs.items():
            seconds,module,*args=job['argv']
            self.assertTrue(0<seconds<=(5400 if key=="268" else 3600),key)
            self.assertRegex(module,r'^mosaic19[.][a-z0-9_.]+$')
            self.assertFalse(any('..' in v or ':' in v and not v[0].isdigit() for v in args))
            self.assertNotIn('test',args)
            self.assertTrue(all(1<=int(i)<=33 for i in job['limits']))

    def test_source(self):
        manifest=json.loads((ROOT/'source.json').read_bytes())
        files=manifest['shards']
        self.assertEqual([x['path'] for x in files],[f'model/model-{i:05}-of-00033.safetensors' for i in range(1,34)])
        self.assertEqual(len({x['sha256'] for x in files}),33)
        self.assertEqual(sum(x['keys'] for x in files),64361)
        self.assertEqual(sum(x['bytes'] for x in files),60165780266)
        self.assertEqual(sum(x['bytes']-x['header_bytes'] for x in files),sum(manifest['payload_by_dtype'].values()))

    def test_priority(self):
        source=(ROOT/'worker.py').read_text()
        scope={}
        exec(source[source.index("priority="):source.index("for p in sorted")],scope)
        priority=scope['priority']
        self.assertTrue(set(priority).issubset(self.jobs))
        self.assertTrue(all(scope['order'](Path(key+'.job')) < scope['order'](Path('001.job')) for key in priority))
        self.assertLess(priority["217"],priority["268"])

    def test_whole_network(self):
        for key in ('123','141','166','172'):
            self.assertEqual(set(map(int,self.jobs[key]['limits'])),set(range(1,34)))
        self.assertIn(166,self.jobs['216']['requires'])
        self.assertEqual(self.jobs['167']['requires'],216)
        self.assertIn(167,self.jobs['217']['requires'])

if __name__=='__main__':
    unittest.main()
