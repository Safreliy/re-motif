import json
import tempfile
import unittest
from pathlib import Path

import torch

from .audit import LUT, Raw


class TestRaw(unittest.TestCase):
    def test_decode(self):
        reference = torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        torch.testing.assert_close(LUT,reference,rtol=0,atol=0,equal_nan=True)

    def test_header_and_block_axes(self):
        name = 'model-00011-of-00033.safetensors'
        bits = torch.arange(256*384).remainder(127).byte().view(256,384)
        scale = torch.tensor([[.1,.2,.3],[.4,.5,.6]])
        n = bits.numel()
        entries = {'w':dict(dtype='F8_E4M3', shape=[256,384], data_offsets=[24,24+n]),
                   'w_scale_inv':dict(dtype='F32', shape=[2,3], data_offsets=[0,24])}
        header = json.dumps(entries).encode()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'model.safetensors.index.json').write_text(json.dumps(
                dict(weight_map={k:name for k in entries})))
            (root/name).write_bytes(len(header).to_bytes(8,'little')+header+
                bytes(scale.view(torch.uint8).flatten())+bytes(bits.flatten()))
            raw = Raw(root)
            w = raw.projection('w',256,384)
            expected = bits.view(torch.float8_e4m3fn).float().reshape(2,128,3,128)
            expected = (expected*scale[:,None,:,None]).reshape(256,384).bfloat16().float()
            self.assertTrue(torch.equal(w,expected))
            self.assertEqual(raw.trace['w']['offset'],len(header)+32)
            with self.assertRaises(ValueError):
                raw.projection('w',384,256)
