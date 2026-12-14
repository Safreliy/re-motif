"""Numerical equivalence of III HL, hard IV lowering, and a frozen support fit."""
import torch
import graph
import iii_rgb as iii
import unittest


class TestHL(unittest.TestCase):
    def test_depth(self):
        for seed in (0,7,111):
            net = iii.make_net(seed,[1,21,31]).double()
            x = torch.randn(3,17,48,dtype=torch.double,
                            generator=torch.Generator().manual_seed(seed))
            y = net(x,selection='hard')
            static = net.compile_hard()(x)
            torch.testing.assert_close(static,y,rtol=0,atol=0)
            torch.testing.assert_close(net(x,selection='ste'),y,rtol=1e-12,atol=1e-12)
            lib,w,g = iii.lower(net)
            self.assertTrue(torch.equal(w[:16,:2],net.bank))
            defs = torch.tensor([[lib[i]['addr'],lib[32+i]['addr']] for i in range(32)])
            self.assertTrue(torch.equal(defs,net.library()['defs']))
            for layer in range(4):
                for i,(kind,args) in enumerate(g['nodes'][layer*96:layer*96+48]):
                    self.assertEqual(kind-65,int(net.addr_logits[0,layer,i].argmax()))
                    self.assertEqual(args[0],144*layer+i)
                    offsets = [2**layer,2 if layer==0 else 1,13,25]
                    route = offsets.index((args[1]-args[0])%48)
                    self.assertEqual(route,int(net.route_logits[0,layer,i].argmax()))
            p = graph.Program(lib,[iii.lower(net,i)[2] for i in range(3)])
            actual = p.scalar(x,w)
            torch.testing.assert_close(actual,y,rtol=1e-12,atol=1e-12)
            print('FP64 max',float((actual-y.detach()).abs().max()))

    def test_rgb(self):
        torch.manual_seed(11)
        x = torch.randn(10,16,3,32,32)
        labels = torch.arange(16)%5
        sets = [(z,labels) for z in x]
        net,_ = iii.fit(sets,0,list(range(10)),5,5,8)
        original = net(iii.patches(x),selection='hard')
        ref = original.reshape(10,16,2,4,2,4,48).mean((3,5)).flatten(2)
        torch.testing.assert_close(ref,iii.feature(net,x),rtol=0,atol=0)
        lib,w,g = iii.lower(net)
        p = graph.Program(lib,[g])
        pred = p(x[:1],w)[0]
        torch.testing.assert_close(pred,ref[0],rtol=1e-5,atol=2e-6)
        source = net.library()
        passed = {k:v.clone() for k,v in source.items()}
        with torch.no_grad():
            transfer,log = iii.fit([sets[1]],1,[1],5,5,8,passed)
            state,_,_,_,error = iii.hard_model(transfer,x[1],labels,5)
        for k,v in source.items():
            self.assertTrue(torch.equal(v,transfer.library()[k]))
        self.assertEqual(state['lib'],lib)
        self.assertTrue(torch.equal(state['w'],w))
        self.assertGreater(log['address_change'],0)
        self.assertGreater(log['route_change'],0)
        self.assertEqual(set(state),{'lib','w','map','head'})
        print('transfer FP32 max',error)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

