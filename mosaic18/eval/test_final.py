import io
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .final import PINS, SEEDS, digest, main, manifest, read, write
from .stream import send, receive
from .verify import verify


def fixture(size=60, total=321863):
    docs = [dict(doc_id=i,tokens=n,nll_sum=float(n)) for i in range(size)
            for n in [total//size + int(i < total%size)]]
    return dict(nll_sum=float(total), tokens=total, ppl=math.e, docs=docs)


class TestFinal(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        jobs = []
        pairs = {}
        recipes = [dict(variant=v,lr=.0005) for v in ('narrow','bank:matrix')]
        for seed in sorted(SEEDS):
            pair = pairs[seed] = ['d'+seed,'b'+seed]
            for i in ([1,0] if seed == '180712' else [0,1]):
                run = pair[i]
                jobs.append(dict(id=run,args=[]))
                d = root/run
                d.mkdir()
                write(d/'args.json', dict(**recipes[i],seed=int(seed),batch=16,context=512,
                      d=1024,layers=12,heads=16,hidden=3072,seconds=420,steps=8192,
                      device='cuda',save=True,eval_every=0,dev_docs=0,stop_at=0))
                (d/'weights.pt').write_bytes(run.encode())
                write(d/'result.json', dict(files=PINS['files'], seed=int(seed),
                    variant=recipes[i]['variant'], tokens=8192*4000,step=4000,
                    params=73425920, dev=fixture(), seconds=420.1, budget_met=True,
                    init_rest_sha256=seed.zfill(64),stream_sha256='a'*64,
                    sha256=digest(d/'weights.pt')))
        self.plan = dict(baseline='narrow',candidate='bank:matrix',pairs=pairs,jobs=jobs,
                         recipes=recipes,package={'mosaic18/train.py':'0'*64})
        write(root/'freeze.json', self.plan)
        self.frozen = manifest(root,self.plan)

    def test_bad(self):
        self.plan['recipes'][1]['lr'] = .00075
        with self.assertRaisesRegex(ValueError,'frozen lr'):
            manifest(self.root,self.plan)
        self.plan['recipes'][1]['lr'] = .0005
        (self.root/'d180711'/'weights.pt').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'weights'):
            manifest(self.root,self.plan)

    def test_deterministic(self):
        for job in self.plan['jobs']:
            job['args'].append('--graph')
            d = self.root/job['id']
            for name in ('args.json', 'result.json'):
                path = d/name
                data = read(path)
                data.update(graph=True, deterministic=True)
                if name == 'result.json':
                    data['workspace'] = ':4096:8'
                import json
                path.write_text(json.dumps(data))
        manifest(self.root, self.plan)
        self.plan['jobs'][0]['args'].clear()
        with self.assertRaisesRegex(ValueError, 'graph'):
            manifest(self.root, self.plan)

    def test_exclusive(self):
        root = self.root
        path = root/'weights-manifest.json'
        write(path,self.frozen)
        sha = digest(path)
        args = ['final','sealed',str(root),'.','--sha256',sha]
        scores = dict(manifest_sha256=sha,split='dev',contrasts=self.frozen['contrasts'],
                      scores={run:fixture() for run in self.frozen['models']})
        sealed = dict(scores,split='sealed',scores={run:fixture(128,690241)
                      for run in self.frozen['models']})
        def fake_digest(p):
            return '0'*64 if str(p).replace('\\','/') == 'mosaic18/train.py' else digest(p)
        with patch('sys.argv',args), patch(__package__+'.final.digest',fake_digest), \
             patch(__package__+'.final.evaluate_all',return_value=sealed) as ev:
            with self.assertRaises(FileNotFoundError):
                main()
            self.assertFalse((root/'sealed-started.json').exists())
            write(root/'dev-result.json',scores)
            main()
            with self.assertRaises(ValueError):
                main()
            ev.assert_called_once()
            verify(root,digest(root/'freeze.json'),sha,True)

    def test_stream(self):
        f = io.BytesIO()
        name = 'd180711'
        send([self.root/name/'weights.pt'],f)
        models = self.frozen['models']
        raw = f.getvalue()
        self.assertEqual(receive(io.BytesIO(raw),[name],models)[name].read(),name.encode())
        with self.assertRaises(EOFError):
            receive(io.BytesIO(raw[:-1]),[name],models)
        with self.assertRaisesRegex(ValueError,'SHA256'):
            receive(io.BytesIO(raw[:-1]+b'x'),[name],models)
