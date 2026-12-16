"""Exercise retrieval audit against a synthetic export, including incomplete copies."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from .audit import RETRIEVAL_KEYS
    from .report import retrieval
else:
    from audit import RETRIEVAL_KEYS
    from report import retrieval


def fixture(kind, seed):
    model = dict(kind='dense' if kind=='narrow' else kind, hidden=256 if kind=='narrow' else 768,
                 seed=seed, seq=64, vocab=4096, d=256, layers=6, heads=4, ports=4, blocks=8)
    manifest = dict(source=hashlib.sha256(b'{}').hexdigest(),train=5851,dev=512,test=512,
                    audit=dict(overlap=0),
                    sha256='0068c19f7562c69b43b142becb8be39b6e8b6c1215f0e8b1deb8f3a9f77324c1')
    common = dict(kind=kind,seed=seed)
    rows = [dict(common,event='start',model=model,manifest=manifest,step=0,train_s=0,
                 params=6163712 if kind=='dense' else 3804416,batch=128,epochs=8)]
    metrics = dict(common,r1=.5,r10=1,mrr=.75,ranks=[1,2]*256)
    rows.append(dict(metrics,event='init_dev',step=0,train_s=0))
    for epoch in range(1,9):
        rows.append(dict(metrics,event='dev',epoch=epoch,step=45*epoch,train_s=epoch,
                         tokens=45*epoch*128**2,tokens_s=45*128**2,loss=1))
    rows.append(dict(metrics,event='test',step=360,train_s=8))
    return ''.join(json.dumps(row)+'\n' for row in rows)


class RetrievalExport(unittest.TestCase):
    def test_grid(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'data').mkdir()
            (root/'data/data.json').write_bytes(b'{}')
            out = root/'retrieval'
            out.mkdir()
            for kind, seed in sorted(RETRIEVAL_KEYS):
                path = out/f'{kind}{seed}.jsonl'
                path.write_text(fixture(kind,seed))
            self.assertIn('Проверено 12 из 12', retrieval(root))
            text = path.read_text()
            path.write_text(text[:text.rfind('\n',0,-1)])
            html = retrieval(root)
            self.assertIn('Проверено 11 из 12', html)
            self.assertIn(f'{kind} {seed}', html)
            path.write_text(text)
            (out/'duplicate.jsonl').write_text(text)
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                retrieval(root)
