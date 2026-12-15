import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from mosaic8.runtime import freeze,archive


class ManifestTest(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(td.name)
        for d in ('pg','fiqa'):
            (Path('data')/d).mkdir(parents=True)
            cache=Path('cache')/d
            cache.mkdir(parents=True)
            for split in ('docs','dev','train','test'):
                (Path('data')/d/(split+'.jsonl')).write_text('{"id":"a","text":"row"}')
                index=cache/(split+'.npy')
                index.write_bytes(b'stub')
                cfg={'sha_text':hashlib.sha256(b'["a", "row"]').hexdigest()}
                index.with_suffix('.json').write_text(json.dumps({'sha256':archive.digest(index),'config':cfg}))
        self.base=Path('base')
        self.base.mkdir()
        for name in ['config.json','pytorch_model.bin','tokenizer.json']:
            (self.base/name).touch()
        Path('PROTOCOL.md').touch()
        self.plan={'variants':[{'id':'v','inputs':[],'comparison':'base','domains':['pg']}]}

    def test_immutable_index(self):
        with patch.object(freeze,'PROTOCOL',archive.digest(Path('PROTOCOL.md'))):
            lock=freeze.build(self.plan,self.base)
            self.assertIn('cache/pg/docs.npy',lock['files'])
            Path('cache/pg/docs.npy').write_bytes(b'other')
            with self.assertRaisesRegex(ValueError,'index hash'):
                freeze.build(self.plan,self.base)

    def test_row_order(self):
        with patch.object(freeze,'PROTOCOL',archive.digest(Path('PROTOCOL.md'))):
            Path('data/fiqa/dev.jsonl').write_text('{"id":"b","text":"row"}')
            with self.assertRaisesRegex(ValueError,'row mismatch'):
                freeze.build(self.plan,self.base)

    def test_labels(self):
        Path('data/pg/test.labeled.jsonl').touch()
        with self.assertRaisesRegex(RuntimeError,'label'):
            freeze.inputs(self.plan)

    def test_unsafe_path(self):
        with self.assertRaises(ValueError):
            freeze.checked('data/../PROTOCOL.md')

    def test_large_reference(self):
        Path('data/weight.pt').write_bytes(b'x'*3_000_000)
        archive.export('result',['data'])
        with tarfile.open('result.tar.gz') as t:
            self.assertNotIn('data/weight.pt',t.getnames())
            manifest=json.load(t.extractfile('result.manifest.json'))
            self.assertEqual(manifest['data/weight.pt']['sha256'],archive.digest(Path('data/weight.pt')))
            self.assertEqual(t.extractfile('data/pg/train.jsonl').read(),Path('data/pg/train.jsonl').read_bytes())


class OperatorTest(unittest.TestCase):
    def test_rebuild_coverage(self):
        from .rebuild_plan import plan
        variants=[]
        for role in ('primary','lora_control'):
            for domain in ('pg','fiqa'):
                seeds=[81,82,83]
                key=domain+'_'+role
                paths=[f'ce/{key}/model.{s}.pt' for s in seeds]
                variants.append(dict(id=key,role=role,seeds=seeds,map_domain=domain,
                                     inputs=paths,sha256={k:'a'*64 for k in paths}))
        jobs=plan(dict(variants=variants))['jobs']
        self.assertEqual(len({j['id'] for j in jobs}),12)
        self.assertTrue(all('--rebuilt-root' in j['argv'] for j in jobs))
        with self.assertRaisesRegex(ValueError,'missing primary'):
            plan(dict(variants=variants[:-1]))
        variants[0]['seeds']=[81]
        with self.assertRaisesRegex(ValueError,'incomplete primary'):
            plan(dict(variants=variants))

    def test_energy(self):
        from .energy import integrate
        values=[(0,100),(4,140),(8,180)]
        self.assertAlmostEqual(integrate(values,2,6)['joules'],560)
        with self.assertRaises(ValueError):
            integrate(values,2,10)
        with self.assertRaises(ValueError):
            integrate([(0,100),(10,100)],0,10)

    def test_submission(self):
        from .enqueue import submit
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            args=['-m','mosaic8.search','--query','Как создать индекс?']
            path=submit('001_search',args,root)
            self.assertEqual(json.loads(path.read_text()),args)
            with self.assertRaises(FileExistsError):
                submit('001_search',args,root)
            with self.assertRaises(ValueError):
                submit('../invalid',args,root)

    def test_restore(self):
        from .restore import restore
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            path='ce/test/a.pt'
            src=root/path
            src.parent.mkdir(parents=True)
            src.write_bytes(b'payload')
            expected={'paths':{path:{'sha256':archive.digest(src)}}}
            with tarfile.open(root/'maps.tar.gz','w:gz') as z:
                z.add(src,arcname=path)
            (root/'training_dev.csv').write_text('map_path,map_archive\n'+path+',maps.tar.gz\n')
            self.assertEqual(restore(root/'new',root,expected),1)
            target=root/'new'/path
            self.assertEqual(target.read_bytes(),b'payload')
            self.assertEqual(restore(root/'new',root,expected),1)
            target.write_bytes(b'changed')
            with self.assertRaises(FileExistsError):
                restore(root/'new',root,expected)
            self.assertEqual(target.read_bytes(),b'changed')
            expected['paths'][path]['sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'invalid SHA256'):
                restore(root/'empty',root,expected)
