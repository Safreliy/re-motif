"""Synthetic stage/marker tests with no corpus or checkpoint access."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .eval_task import make_task


class StageTest(unittest.TestCase):
    def test_stage(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pairs = {str(s):['d'+str(s),'b'+str(s)] for s in range(180711,180714)}
            def write(name, obj):
                path = root / name
                path.write_text(json.dumps(obj))
                return hashlib.sha256(path.read_bytes()).hexdigest()
            f = write('freeze.json', dict(pairs=pairs))
            ids = [name for p in pairs.values() for name in p]
            for name in ids:
                (root / name).mkdir()
                write(name+'/result.json', dict(seconds=420.01,sha256='a'*64))
            with self.assertRaises(ValueError):
                make_task(root,'weights','0'*64)
            self.assertEqual(make_task(root,'weights',f)['args'][-1],f)
            w = write('weights-manifest.json',{})
            self.assertEqual(make_task(root,'dev',w)['id'],'eval_dev')
            with self.assertRaises(FileNotFoundError):
                make_task(root,'sealed',w)
            write('dev-result.json', dict(manifest_sha256=w,scores=dict.fromkeys(ids)))
            self.assertEqual(make_task(root,'sealed',w)['id'],'eval_sealed')
            write('sealed-started.json',{})
            with self.assertRaises(ValueError):
                make_task(root,'sealed',w)
