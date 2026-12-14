"""Portable bundle and independent forward validation."""
import unittest

import numpy as np
import torch

if __package__:
    from .depth import Deep
    from .depth_codec import verify,unpack
    from .depth_replay import predict
    from .depth_types import effective
else:
    from depth import Deep
    from depth_codec import verify,unpack
    from depth_replay import predict
    from depth_types import effective


class Codec(unittest.TestCase):
    def test_roundtrip(self):
        torch.set_num_threads(1)
        x = np.random.default_rng(719).normal(size=(4,7,64))
        labels = np.arange(20).reshape(4,5).tolist()
        for level in (1,2,3):
            for mixed in (False,True):
                net = Deep(level,mixed,111,[1,2,3,4])
                doc = dict(level=level,mixed=mixed,bits=net.bits(),
                           library={k:v.tolist() for k,v in net.library().items()})
                model = dict(routes=net.hard("route").tolist(),indices=net.hard("addr").tolist(),
                             width=net.hard("width").tolist() if level==1 and mixed else None,
                             head=net.head.tolist(),bias=net.bias.tolist())
                payload = verify(doc,model,labels)
                desc,decoded,_ = unpack(payload)
                logits = predict(desc,decoded,x)
                actual = net.double()(torch.from_numpy(x),mode="hard").detach().numpy()
                np.testing.assert_allclose(logits,actual,atol=1.e-12,rtol=1.e-12)
                for byte in (0,5,32,len(payload)-1):
                    corrupted = bytearray(payload)
                    corrupted[byte] ^= 8
                    with self.assertRaises(ValueError):
                        unpack(corrupted)

    def test_private_symmetry(self):
        lib = dict(bank=[[1,2],[3,4],[5,6],[7,8],[-3,-4],[-6,5],[-8,7],[11,0],[15,0]],
                   defs=[[[0,1],[2,3]],[[4,0],[5,6]],[[0,0],[2,3]],[[0,1],[7,8]]],
                   width=[1,1,1,0])
        signatures,_ = effective(lib)
        self.assertEqual(signatures[0],signatures[1])
        self.assertEqual(signatures[2],signatures[3])
        self.assertNotEqual(signatures[0],signatures[2])


if __name__=="__main__":
    unittest.main()
