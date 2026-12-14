"""Integration checks against graph.Program and controls on exact uint8 RGB."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import graph, library, controls, replay, export, codec


class TestReplay(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(107)
        torch.set_num_threads(1)
        self.rgb = np.random.default_rng(738).integers(256,size=(12,3,32,32),dtype=np.uint8)
        self.x = (torch.from_numpy(self.rgb).float()-127.5)/127.5
        self.classes = [1,3,5,8,9]
        self.h = torch.randn(193,5)*.1

    def roundtrip(self, ckpt, method, reference):
        pair = export.encode(ckpt,method,self.classes)
        with tempfile.TemporaryDirectory() as folder:
            paths = export.save(folder,pair)
            self.assertEqual(sum(f.stat().st_size for f in Path(folder).glob("*"))*8,
                             codec.cost(*pair)["n1"])
            model = export.load(Path(folder)/paths["task"])
        ids, scores = replay.infer(model,self.rgb, batch=5)
        np.testing.assert_allclose(scores, reference.detach().numpy(), rtol=2e-5, atol=1e-5)
        np.testing.assert_array_equal(ids, np.array(self.classes)[reference.argmax(1).numpy()])
        if pair[0]:
            self.assertRaises(ValueError,export.decode,pair[0]+b"1",pair[1])
        return model

    def test_graph(self):
        lib,w = library.base(123)
        lib.append(dict(n=4,nodes=[[0,[0,1,2,3]],[1,[4,5,6,7]]],out=[8,9,10,11],gen=1))
        lib.append(dict(n=4,nodes=[[len(lib)-1,[0,1,2,3]],[0,[4,5,6,7]]],
                        out=[8,9,10,11],gen=2))
        for mode in ("free","fixed","iii"):
            m = library.make_map(lib,318,mode)
            y = graph.predict(graph.Program(lib,[m])(self.x,w)[0],self.h)
            model = self.roundtrip(dict(lib=lib,w=w,map=m,head=self.h),mode,y)
            self.assertTrue(np.any(replay.infer(model,self.rgb[:,::-1])[1] != y.numpy()))

    def test_controls(self):
        y = torch.arange(len(self.x))%5
        q = controls.q4(self.x,y,5)
        self.roundtrip(dict(state_dict=q),"linear_q4",controls.predict_q4(self.x,**q))
        cnn = controls.cnn(5).eval()
        self.roundtrip(dict(state_dict=cnn.state_dict()),"cnn",cnn(self.x))
        self.roundtrip(dict(head=self.h),"head_only",graph.predict(controls.flat_features(self.x),self.h))

    def test_int4(self):
        q = torch.arange(-8,8,dtype=torch.int8).repeat(960).reshape(3072,5)
        np.testing.assert_array_equal(export.unpack4(export.pack4(q).numpy(),5),q.numpy())


if __name__ == "__main__":
    unittest.main()
