import unittest
import numpy as np
import codec


class TestCodec(unittest.TestCase):
    def test_states(self):
        state = {1: (True, False, None, -3, 155, 2.5, "тест", b"NM"),
                 "lib": [dict(n=2, act=["relu"], addr=[1], gen=0)]}
        shared = codec.pack(state)
        self.assertEqual(codec.unpack(shared), state)
        self.assertEqual(codec.pack(dict(reversed(list(state.items())))), shared)
        for v in (shared[:-1], shared+b"1", b"X"+shared[1:],
                  shared[:-1]+bytes([shared[-1]^1])):
            self.assertRaises(ValueError, codec.unpack, v)
        self.assertEqual(codec.pack(None), b"")
        self.assertEqual(codec.cost(b"abc", b"de"),
                         dict(shared=24, task=16, n1=40, n16=280, n100=1624))

    def test_numpy(self):
        for name in codec.DTYPES:
            if name == "bfloat16":
                continue
            for x in (np.arange(48).astype(name).reshape(6,8).T[:,::2],
                      np.array(0, dtype=name), np.zeros((0,8), dtype=name)):
                data = codec.pack(x)
                np.testing.assert_array_equal(x, codec.unpack(data), strict=True)
                self.assertEqual(codec.pack(codec.unpack(data)), data)

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        for name in codec.DTYPES:
            for x in (torch.arange(48).reshape(6,8).T[:,::2], torch.tensor(0),
                      torch.zeros(0,8)):
                x = x.to(getattr(torch, name))
                data = codec.pack(x)
                torch.testing.assert_close(codec.unpack(data), x, rtol=0, atol=0)
                if name != "bfloat16":
                    np.testing.assert_array_equal(x.numpy(), codec.unpack(data, numpy=True), strict=True)
                self.assertEqual(codec.pack(codec.unpack(data)), data)


if __name__ == "__main__":
    unittest.main()
