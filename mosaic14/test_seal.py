import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data import sha
from local_bpe import LocalBPE, byte_map
from seal import key, seal


class SealTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        vocab={s:i+1 for i,s in byte_map().items()}
        vocab.update({"ab":257,"abc":258,"12":259,"a1":260})
        config=dict(pre_tokenizer=dict(type="ByteLevel",add_prefix_space=False),
                    model=dict(type="BPE",vocab=vocab,merges=["a b",["ab","c"],"1 2","a 1"]))
        path=self.root/"tokenizer.json"
        path.write_text(json.dumps(config))
        self.tok=LocalBPE(path)

    def test_boundaries(self):
        self.assertEqual(self.tok.encode("abc12a1"),[258,259,98,50])
        for s in ("привет 🚆\n", "two   words\n", "abc won't 0123", "¼\u00a0Å"):
            self.assertEqual(self.tok.decode(self.tok.encode(s)),s)

    def test_order_and_rejections(self):
        root=self.root
        train=[f"= Title {i} =\nbody {i}\n" for i in range(2054)]
        order=list(range(len(train)))
        random.Random(42).shuffle(order)
        train[order[2048]]="= OLD =\nnew\n"
        train[order[2049]]="= Novel =\n  copied   body\n"
        train[order[2050]]="= Existing =\ntext\n"
        train[order[2052]]="= Another =\nunique held body\n"
        train[order[2051]]="= Other =\nunique held body\n"
        (root/"wiki.train.raw").write_text("".join(train),encoding="utf8")
        splits={}
        for split,docs in (("train",[train[i] for i in order[:2048]]),
                           ("dev",["= old =\nprevious\n","= Dev =\ncopied body\n"]),
                           ("test",["= Existing =\ntext\n"])):
            ids=[]
            idx=[0]
            for doc in docs:
                ids.extend([0]+self.tok.encode(doc))
                idx.append(len(ids))
            np.asarray(ids,"<u2").tofile(root/(split+".bin"))
            np.asarray(idx,"<i8").tofile(root/(split+".idx"))
            splits[split]=dict(docs=len(docs),tokens=len(ids))
        files={p.name:sha(p) for p in root.iterdir()}
        meta=root/"data.json"
        meta.write_text(json.dumps(dict(seed=42,splits=splits,files=files)))
        out=root/"new"
        seal(root,out,2,sha(meta))
        manifest=json.loads((out/"manifest.json").read_text())
        self.assertEqual(manifest["version"],2)
        self.assertEqual([d["rank"] for d in manifest["docs"]],[2051,2053])
        self.assertEqual(manifest["skipped"],dict(normalized=2049,title=1,body_or_bpe=2))
        self.assertEqual(manifest["docs"][0]["title"],key("= Other ="))
        (root/"test.bin").write_bytes(b"")
        with self.assertRaisesRegex(ValueError,"test.bin"):
            seal(root,root/"other",2,sha(meta))
