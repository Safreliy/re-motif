import unittest
import torch
from torch.nn import functional as F
from .packed import pack, unpack, Packed, Experts


class Tests(unittest.TestCase):
    def test_codebook(self):
        for b in (2,3,4,8):
            x = (torch.arange(256)%(2**b)-2**(b-1)+.5).reshape(1,-1)
            if b == 8:
                x = x.reshape(2,128).T.contiguous().flatten()[None]
                x[0,128] = -127.5
            x = torch.cat((x,x*0,x*2),0)
            q,s = pack(x,b)
            self.assertEqual(q.numel()*8,b*x.numel())
            torch.testing.assert_close(unpack(q,s,b).float(),x)

    def test_routes(self):
        torch.manual_seed(1901)
        m = Experts(torch.randn(5,256,128),torch.randn(5,128,128),2,'cpu')
        x = torch.randn(3,128).bfloat16()
        ids = torch.tensor([[2,1],[3,1],[2,0]])
        p = torch.rand(3,2).bfloat16()
        ref = []
        for row,ix,coef in zip(x,ids,p):
            values = []
            for e,c in zip(ix,coef):
                g,u = (m.gu.rows(e) @ row).chunk(2)
                values.append((m.down.rows(e) @ (F.silu(g)*u))*c)
            ref.append(sum(values))
        for n in (1,3):
            torch.testing.assert_close(m(x[:n],ids[:n],p[:n]),torch.stack(ref[:n]))

    def test_batched(self):
        torch.manual_seed(19)
        m = Experts(torch.randn(19,256,128),torch.randn(19,128,128),3,'cpu')
        x = torch.randn(51,128).bfloat16()
        ids = torch.randn(51,19).topk(8).indices
        ids[:33] = ids[0].clone()
        p = torch.rand(51,8).bfloat16()
        torch.testing.assert_close(m(x,ids,p),torch.cat([m(a[None],b[None],c[None])
                                    for a,b,c in zip(x,ids,p)]),rtol=0,atol=0)

    def test_cache(self):
        from .storage import cache_bytes
        a = torch.ones(512)
        tree = dict(keys=a[2:],values=[a[:5],a[:2].clone()])
        tree['self'] = tree
        self.assertEqual(cache_bytes(tree),{'cpu':514*4})

    @unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
    def test_offload(self):
        m = Experts(torch.randn(19,256,128),torch.randn(19,128,128),4,'cuda')
        x = torch.randn(33,128,device='cuda').bfloat16()
        ids = torch.randn(33,19,device='cuda').topk(8).indices
        p = torch.rand(33,8,device='cuda').bfloat16()
        expected = [m(x[:n],ids[:n],p[:n]) for n in (1,33)]
        m.cpu()
        for n,y in zip((1,33),expected):
            torch.testing.assert_close(y,m(x[:n],ids[:n],p[:n]),atol=0,rtol=0)

    def test_scoring(self):
        import hashlib
        import struct
        from .scoring import score,check_document
        text = 'Слой 0'
        doc = dict(text=text,split='dev',id=32,sha256=hashlib.sha256(text.encode()).hexdigest())
        check_document(doc,'dev')
        with self.assertRaises(ValueError):
            check_document(doc,'train')
        with self.assertRaises(ValueError):
            check_document(dict(doc,text=text+' '),'dev')
        ids = (torch.arange(67)%11)[None,:]
        h = F.one_hot(ids[0,1:],11).float()
        row = score(torch.nn.Identity(),h,ids)
        self.assertEqual(row['token_sha256'],hashlib.sha256(struct.pack('<67i',*ids.flatten())).hexdigest())
        self.assertEqual((row['targets'],row['correct']),(66,66))
        self.assertAlmostEqual(row['nll'],F.cross_entropy(h,ids[0,1:],reduction='sum').item(),places=4)

    def test_mixed(self):
        torch.manual_seed(1901)
        gu = torch.randn(17,256,128).bfloat16()
        d = torch.randn(17,128,128).bfloat16()
        selected = [9,1,0,13,10,2,16,14]
        m = Experts(gu,d,2,'cpu',selected=selected)
        order = torch.randperm(len(gu))
        for mod,w in ((m.gu,gu),(m.down,d)):
            ref = torch.stack([unpack(*pack(w[i],b),b)
                               for i in order.tolist() for b in [3 if i in selected else 2]])
            torch.testing.assert_close(mod.rows(order,m.slots(order)),ref,rtol=0,atol=0)
        width = gu[0].numel()+d[0].numel()
        size = sum(x.numel()*x.element_size() for x in m.buffers())
        self.assertEqual(size,width*((2*len(gu)+len(selected))*16+2*len(gu))//128+2*len(gu))
        x = torch.randn(10,128).bfloat16()
        ids = torch.rand(10,len(gu)).topk(8).indices
        p = torch.rand(10,8).bfloat16().float()
        torch.testing.assert_close(m(x,ids,p),torch.cat([m(a[None],b[None],c[None])
                                    for a,b,c in zip(x,ids,p)]),rtol=0,atol=0)

    def test_stream(self):
        from .stream import stream_experts
        torch.manual_seed(1902)
        gu = torch.randn(19,256,128).bfloat16()
        d = torch.randn(19,128,128).bfloat16()
        for bits,selected in [(2,None),(3,None),(2,[16,2,17,18,1])]:
            full = Experts(gu,d,bits,'cpu',selected)
            m = stream_experts(zip(gu.split(8),d.split(8)),19,bits,'cpu',selected)
            idx = torch.randperm(19)
            for name in ('gu','down'):
                torch.testing.assert_close(getattr(m,name).rows(idx,m.slots(idx)),
                    getattr(full,name).rows(idx,full.slots(idx)),atol=0,rtol=0)
            self.assertEqual(sum(v.nbytes for v in m.buffers()),sum(v.nbytes for v in full.buffers()))

    def test_bank_union(self):
        from .bank import PackedBank
        torch.manual_seed(1919)
        state = dict(ids=torch.randint(9,(17,2)),coef=torch.randn(17,2),gain=torch.randn(9,128))
        w = {}
        for name in ('gate','up','down'):
            chunks = []
            for b,n in ((6,1),(5,2),(4,2),(3,2),(2,2)):
                q,s = pack(torch.randn(n,128,128),b)
                state[f'{name}_q{b}'],state[f'{name}_s{b}'] = q,s
                chunks.append(unpack(q,s,b))
            w[name] = torch.cat(chunks)
        from .bank import coalesce
        m = coalesce(PackedBank(state),'cpu')
        self.assertEqual(len({b.untyped_storage().data_ptr() for b in m.buffers()}),1)
        for key,w0 in state.items():
            torch.testing.assert_close(getattr(m,key),w0,rtol=0,atol=0)
        x = torch.randn(30,128).bfloat16()
        ids = torch.rand(30,17).topk(8).indices
        p = torch.rand(30,8).bfloat16()
        xall = x[None].expand(9,-1,-1)
        h = F.silu(xall.bmm(w['gate'].mT))*xall.bmm(w['up'].mT)
        y = (h.float()*state['gain'][:,None]).bfloat16().bmm(w['down'].mT)
        branches = y[state['ids'][ids],torch.arange(len(x))[:,None,None]]
        ref = ((branches.float()*state['coef'][ids][...,None]).sum(2)*p[...,None]).sum(1)
        for n in (1,30):
            out = m(x[:n],ids[:n],p[:n])
            self.assertLess(float((out.float()-ref[:n]).norm()/ref[:n].norm()),.004)

            m.ordered = True
            ordered = m(x[:n],ids[:n],p[:n])
            torch.testing.assert_close(ordered,out,rtol=.008,atol=.001)
            m.ordered = False

        m.cap = 4
        beta = m.aggregate(ids,p)
        self.assertTrue((beta.ne(0).sum(1)<=4).all())
        capped = (y.float()*beta.T[...,None]).sum(0)
        self.assertLess(float((m(x,ids,p).float()-capped).norm()/capped.norm()),.004)

    def test_wddm_filter(self):
        from .wddm import reduce_samples
        samples = {'pid_12_luid_1_phys_0':128,'pid_12_luid_1_phys_1':32,
                   'pid_123_luid_1_phys_0':3,'_Total':163}
        self.assertEqual(reduce_samples(samples,12),160)
        self.assertIsNone(reduce_samples(samples,7))

    def test_head_sliced(self):
        from .attention import head_sliced
        from types import SimpleNamespace
        torch.manual_seed(1901)
        m = SimpleNamespace(num_key_value_groups=8,training=False)
        for n in (1,65):
            q = torch.randn(1,16,n,256).bfloat16()
            k,v = torch.randn(2,1,2,129,256).bfloat16()
            mask = torch.zeros(1,1,n,129,dtype=q.dtype)
            mask[...,1::3] = -torch.inf
            logits = (q @ k.repeat_interleave(8,1).mT)/16+mask
            ref = logits.softmax(-1,dtype=torch.float32).bfloat16() @ v.repeat_interleave(8,1)
            y,_ = head_sliced(m,q,k,v,mask,1/16)
            torch.testing.assert_close(y,ref.transpose(1,2),rtol=0,atol=0)
