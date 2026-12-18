from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .final import PINS, digest, main, manifest, write
from .test_paired import fixture


class TestFinal(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = [dict(baseline='a', candidate='b', pairs={'170701':['a','b']})]
        for run in 'ab':
            d = self.root/run
            d.mkdir()
            write(d/'args.json', dict(variant=run, seed=170701, batch=16, context=512))
            (d/'weights.pt').write_bytes(b'fixture')
            write(d/'result.json', dict(files=PINS['files'], seed=170701, variant=run,
                                        tokens=8192, step=1, params=1, dev=fixture(0),
                                        sha256=digest(d/'weights.pt')))

    def test_bad(self):
        self.plan[0]['pairs'] = {'170702':['a','b']}
        with self.assertRaisesRegex(ValueError, 'unmatched seed'):
            manifest(self.root, self.plan)
        self.plan[0]['pairs'] = {'170701':['a','b']}
        (self.root/'a'/'weights.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'weights'):
            manifest(self.root, self.plan)

    def test_exclusive(self):
        path = self.root/'freeze.json'
        write(path, manifest(self.root, self.plan))
        sha = digest(path)
        args = ['final', 'sealed', str(self.root), '.', '--sha256', sha]
        with patch('sys.argv', args), patch(__package__+'.final.evaluate_all', return_value={}) as ev:
            with self.assertRaises(FileNotFoundError):
                main()
            write(self.root/'dev-result.json', dict(manifest_sha256=sha, scores=dict(a={}, b={})))
            main()
            with self.assertRaises(FileExistsError):
                main()
            ev.assert_called_once()

    def test_stream(self):
        import io
        from .stream import send, receive
        f = io.BytesIO()
        send([self.root/'a'/'weights.pt'], f)
        models = manifest(self.root, self.plan, ['a'])['models']
        raw = f.getvalue()
        self.assertEqual(receive(io.BytesIO(raw), ['a'], models)['a'].read(), b'fixture')
        with self.assertRaises(EOFError):
            receive(io.BytesIO(raw[:-1]), ['a'], models)
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            receive(io.BytesIO(raw[:-1]+b'x'), ['a'], models)
        with self.assertRaisesRegex(ValueError, 'stdin ids'):
            manifest(self.root, self.plan, ['a','a'])

    def test_smoke_dev_only(self):
        import io
        from .stream import send
        with patch('sys.stdin') as stdin, patch('sys.argv', [
            'final', 'smoke', str(self.root), '.', '--stdin', 'a'
        ]), patch(__package__+'.final.check'), patch(
            __package__+'.final.evaluate_all', return_value={'scores':{'a':fixture(0)}}
        ) as ev:
            stdin.buffer = io.BytesIO()
            send([self.root/'a'/'weights.pt'], stdin.buffer)
            stdin.buffer.seek(0)
            main()
            self.assertEqual(ev.call_args.args[3], 'dev')
            self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['a','b'])
