import unittest
import torch
from . import encode, decode, gather, payload


class Codec(unittest.TestCase):
    def test_rows(self):
        x = torch.randn(17,128,generator=torch.Generator().manual_seed(19))
        x[0].zero_()
        ids = torch.tensor([[0,1,4],[4,16,7]])
        prev = 1
        for bits in (1,2,3,4):
            p,s = encode(x,bits)
            y = decode(p,s,bits)
            self.assertEqual(p.nbytes+s.nbytes,payload(bits,17))
            self.assertTrue(torch.equal(y[ids],gather(p,s,ids,bits)))
            self.assertEqual(y[0].abs().sum(),0)
            err = (x-y).square().mean().item()
            self.assertLess(err,prev)
            prev = err
            if bits == 1:
                self.assertTrue(torch.equal(y,x.sign()*x.abs().mean(-1,True).bfloat16()))

    def test_planes(self):
        for bits in (1,2,3,4):
            codes = torch.arange(128) % (2**bits)
            p = torch.tensor([sum(((int(c)>>b)&1)<<j for j,c in enumerate(group))
                              for b in range(bits) for group in codes.split(8)],dtype=torch.uint8)
            self.assertTrue(torch.equal(decode(p,torch.ones(1),bits),codes*2-(2**bits-1)))

    def test_embedding(self):
        from . import PLETable
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from safetensors.torch import save_file

        class Small(PLETable):
            shard_count,shard_rows = 3,7

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = torch.arange(21*128).reshape(21,128).remainder(29).to(torch.float8_e4m3fn)
            tensors = {Small.prefix+f"shard_{i}.weight":v for i,v in enumerate(x.split(7))}
            tensors[Small.prefix+"weight_scale"] = torch.tensor([.125],dtype=torch.bfloat16)
            save_file(tensors,root/"fixture.safetensors")
            (root/"model.safetensors.index.json").write_text(json.dumps(
                {"weight_map":dict.fromkeys(tensors,"fixture.safetensors")}))
            ids = torch.tensor([[[20,6,7,7,0,8,14]]])
            for b in range(5):
                table = Small(root,b,"cpu",chunk=3)
                ref = x.bfloat16()[ids]*.125
                if b:
                    ref = decode(*encode(ref,b),b)
                self.assertTrue(torch.equal(table(ids),ref))

    def test_local(self):
        from .local import Intervene,compare
        from . import PLETable

        class Fixture(torch.nn.Module):
            dequant = PLETable.dequant
            multiplier = .125
            weight = torch.empty(0)
            raw = torch.randn(256,128).to(torch.float8_e4m3fn).view(torch.uint8)

            def raw_rows(self,ids):
                return self.raw[ids]

            def forward(self,ids):
                return self.dequant(self.raw_rows(ids))
        source = Fixture()
        mod = Intervene(source)
        ids = torch.arange(256).reshape(1,16,16)
        sizes = mod.fit(torch.arange(220))
        self.assertEqual(sizes["q1_hot"]-sizes["q1"],220*132+2)
        for mod.mode in sizes:
            y = mod(ids)
            self.assertTrue(y.isfinite().all())
            if mod.mode=="q1_hot":
                self.assertTrue(torch.equal(y.flatten(0,2)[:220],source(torch.arange(220))))
        r = dict(ids=ids,ple=y,x=y,out=y)
        self.assertEqual(compare(r,r)["overlap"],1.)

    def test_hybrid(self):
        from unittest.mock import patch
        from . import hybrid, PLETable
        from .local import qdq
        raw = torch.randn(64,128).to(torch.float8_e4m3fn).view(torch.uint8)

        def fixture(self,root,bits=0,device="cpu"):
            torch.nn.Module.__init__(self)
            self.bits = bits
            self.multiplier = .125
            self.weight = torch.empty(0)
            self.parts = [raw]
            if bits:
                self.packed,self.scale = encode(self.dequant(raw),1)

        ids = torch.arange(64).reshape(16,4).T.unsqueeze(0)
        hot = torch.arange(0,64,3)
        x = raw[ids].view(torch.float8_e4m3fn).bfloat16()*.125
        info = dict(ngram_heads_offsets=torch.arange(16)*4,ngram_heads_vocab_sizes=[4]*16)
        with patch.object(PLETable,"__init__",fixture),patch.object(hybrid,"training_ids",return_value=hot),patch.object(hybrid,"layout",return_value=info):
            a = hybrid.HotTable(device="cpu")(ids)
            b = hybrid.HybridTable(device="cpu")(ids)
        ref = qdq(x,1)
        self.assertTrue(torch.equal(a,torch.where((ids%3==0)[...,None],x,ref)))
        ref[...,2,:] = qdq(x[...,2,:],2)
        self.assertTrue(torch.equal(b,ref))

    def test_compact(self):
        from .compact import CompactTable,pack_scale,unpack_scale
        from unittest.mock import patch
        from . import PLETable
        s = torch.cat([torch.arange(256)%16,torch.ones(256)*3,torch.zeros(256)]).bfloat16()
        ids = torch.arange(len(s)-1,-1,-1)
        self.assertTrue(torch.equal(unpack_scale(*pack_scale(s),ids).flatten(),s[ids]))
        raw = torch.randn(32768,128).to(torch.float8_e4m3fn).view(torch.uint8)
        class Tiny:
            parts = raw.split(19001)
            shard_rows = 19001
            multiplier = .125
            dequant = PLETable.dequant
        with patch("mosaic19.ple.compact.ROWS",32768),patch("mosaic19.ple.compact.PLETable",return_value=Tiny()):
            m = CompactTable(device="cpu")
        signs,scale = encode(Tiny().dequant(raw),1)
        self.assertTrue(torch.equal(signs,m.sign))
        self.assertTrue(torch.equal(m.code,pack_scale(scale)[0]))
        idx = torch.tensor([0,19000,19001,32767,1])
        self.assertLess(float((m(idx)-decode(signs[idx],scale[idx],1)).abs().max()),.01)

    def test_compact_hot(self):
        from unittest.mock import patch
        from . import compact_hot, PLETable
        x = torch.randn(32,128).to(torch.float8_e4m3fn).view(torch.uint8)
        class Exact:
            parts = [x]
            multiplier = .125
            shard_rows = 32
            shard_count = 1
            raw_rows = PLETable.raw_rows
        class Base(torch.nn.Module):
            weight = torch.empty(0)
            def forward(self,ids):
                return torch.ones((*ids.shape,128),dtype=torch.bfloat16)
        idx = torch.tensor([2,3,9,11])
        with patch.object(compact_hot,"training_ids",return_value=idx),patch.object(compact_hot,"CompactTable",return_value=Base()),patch.object(compact_hot,"PLETable",return_value=Exact()):
            m = compact_hot.CompactHotTable(device="cpu")
        ids = torch.tensor([[0,3,31,9,1,3,11,2]])
        y = x[ids].view(torch.float8_e4m3fn).bfloat16()*.125
        self.assertTrue(torch.equal(m(ids),torch.where(torch.isin(ids,idx)[...,None],y,torch.ones_like(y))))
        self.assertEqual(m.storage_bytes,len(idx)*132+2)
