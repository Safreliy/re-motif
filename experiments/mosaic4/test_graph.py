"""Run with python experiments/mosaic4/test_graph.py."""
import copy
import json
import unittest
import torch

import graph
import library
import scalar_reference
import search


def example():
    lib = [
        dict(n=1,addr=[0,1,2],act=['tanh','id','silu'],gen=0),
        dict(n=3,addr=[3],act=['relu'],gen=0),
        dict(n=2,addr=[4,5],act=['id','silu'],gen=0),
        dict(n=2,nodes=[[0,[0]],[1,[2,3,1]],[2,[4,5]]],out=[6,7],gen=1),
        dict(n=2,nodes=[[3,[1,0]],[3,[0,2]],[1,[3,5,5]]],out=[6,4],gen=2),
    ]
    a = dict(n=3,nodes=[[4,[0,1]],[2,[3,2]],[4,[4,5]],[1,[7,7,6]]],out=[9,8,5,8])
    b = dict(n=3,nodes=[[2,[1,0]],[1,[2,2,3]]],out=[4,5,2,3])
    return lib,a,b


class GraphTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_nested_grad(self):
        lib,a,b = example()
        w = torch.randn(6,4,dtype=torch.double)*.4
        w[3,-1] = 1.
        x = torch.tensor([[.11,.27,-.9]],dtype=torch.double,requires_grad=True)
        d = torch.randn(2,1,4,dtype=torch.double)
        model = graph.Program(lib,[a,b])
        y = model.scalar(x,w.requires_grad_())
        (y*d).sum().backward()
        dx,dw = torch.zeros_like(x),torch.zeros_like(w)
        for g,v,dy in zip([a,b],y,d):
            ref,rx,rw = scalar_reference.run(lib,g,w.tolist(),x[0].tolist(),dy[0].tolist())
            flat = scalar_reference.run(lib,graph.expand(lib,g),w.tolist(),x[0].tolist())
            self.assertEqual(ref,flat)
            torch.testing.assert_close(v[0],v.new_tensor(ref),atol=1e-12,rtol=1e-12)
            dx += dx.new_tensor(rx)
            dw += dw.new_tensor(rw)
        torch.testing.assert_close(dx,x.grad,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(dw,w.grad,atol=1e-12,rtol=1e-12)
        self.assertTrue(torch.autograd.gradcheck(model.scalar,(x,w),eps=1e-6))
        print('max absolute gradient errors',float((dx-x.grad).abs().max()),float((dw-w.grad).abs().max()))

    def test_invalid(self):
        lib,a,b = example()
        for bad in (-1,3,4,19):
            copylib = copy.deepcopy(lib)
            copylib[3]['nodes'][1][0] = bad
            with self.assertRaises(ValueError):
                graph.validate(copylib)
        for g in (dict(b,out=[]),dict(b,out=[-1]),dict(b,out=[200]),dict(b,out=[4]),
                  dict(b,nodes=[[2,[0,1]],[1,[3,3,4]]],out=[5]),
                  dict(b,nodes=[[2,[0,1]],[1,[3,2,5]]]),
                  dict(b,nodes=[[2,[0]],[1,[3,2,4]]])):
            with self.assertRaises(ValueError):
                graph.Program(lib,[g])
        with self.assertRaises(ValueError):
            graph.validate(lib,torch.zeros(4,4))
        with self.assertRaises(ValueError):
            graph.expand(lib,a,budget=4)

    def test_mine_reuse(self):
        for seed in range(5):
            lib,w = library.base(seed)
            for gen in (1,2):
                maps = [library.make_map(lib,i) for i in range(4)]
                proposals = library.propose(lib,maps,gen,seed,16)
                old = len(lib)
                for a in proposals:
                    source = maps[a['source_task']]
                    self.assertEqual(source['nodes'][a['source_pos']][0],a['type']['nodes'][0][0])
                    self.assertEqual(lib[a['type']['nodes'][0][0]]['gen'],gen-1)
                    g = library.replace(lib,source,gen,old)
                    self.assertEqual(sum(k==old for k,_ in g['nodes']),6 if gen==1 else 3)
                    graph.expand(lib+[a['type']],g)
                lib.extend(a['type'] for a in proposals)
                graph.validate(lib,w)
            r,rw = library.randomize(lib,w,seed+1)
            torch.testing.assert_close(w.norm(dim=1),rw.norm(dim=1))
            for mode in ('fixed','free','iii'):
                for i in range(50):
                    g = library.make_map(lib,i,mode)
                    graph.expand(lib,g)
                    graph.expand(r,g)
                    if mode=='iii':
                        self.assertTrue(all((v-u)%48 in (45,47,1,3) for _,(u,v) in g['nodes']))

    def test_rgb_and_codec(self):
        import codec
        x = torch.randn(20,3,32,32)
        y = torch.arange(20)%5
        tasks = [(x,y,x.flip(0),y.flip(0))]*2
        lib,w,history = search.fit_source(tasks,0,'cpu',steps=6,batch=8,population=8)
        json.dumps(history,allow_nan=False)
        self.assertEqual([h['survivors'] for h in history],[4,4])
        initial = copy.deepcopy(lib)
        for discrete in (True,False):
            g,head,log = search.adapt(lib,w,x,y,5,21,candidates=4,discrete=discrete)
            if discrete:
                self.assertTrue(torch.equal(head,search.fixed_head(5)))
            program = graph.Program(lib,[g])
            pred = graph.predict(program(x,w)[0],head)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertFalse(torch.equal(pred,graph.predict(program(x.flip(1),w)[0],head)))
            obj = codec.unpack(codec.pack(dict(lib=lib,w=w,map=g,head=head)))
            p = graph.Program(obj['lib'],[obj['map']])
            replay = graph.predict(p(x,obj['w'])[0],obj['head'])
            self.assertTrue(torch.equal(pred,replay))
            # Evaluate one whole image with the nested scalar interpreter.
            expected = torch.zeros(4,48,dtype=torch.double)
            rows = w.tolist()
            for i in range(8):
                for j in range(8):
                    patch = x[0,:,4*i:4*i+4,4*j:4*j+4].flatten().tolist()
                    values = scalar_reference.run(lib,g,rows,patch)
                    expected[2*(i//4)+j//4] += expected.new_tensor(values)/16
            torch.testing.assert_close(expected.flatten(),p(x[:1].double(),w.double())[0,0],
                                       atol=1e-11,rtol=1e-11)
        self.assertEqual(initial,lib)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

