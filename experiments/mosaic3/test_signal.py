from pathlib import Path
import sys
import unittest

import numpy as np
import torch

if __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
from export import compile_graph, predict
from model import Mosaic
from signal_branches import eval_pair
from signal_val import bits, forward, packet, restore, start


class Signal(unittest.TestCase):
    def test_branch_reconstruction(self):
        torch.set_num_threads(1)
        lib = Mosaic(hier=True,M=8,seed=345).library()
        net,_ = start(lib,204,2,8)
        with torch.no_grad():
            net.reals[:,-1] = torch.tensor([.2,.3,-.1,.6,.15])
        x = torch.randn(4,50,64,generator=torch.Generator().manual_seed(1024))
        z = forward(net,x,True,mode="hard").detach().numpy()
        rows,flag = restore(packet(net,lib,[list(range(5))]*4,True))
        self.assertTrue(flag)
        for j,row in enumerate(rows):
            logits,details = eval_pair(row,row,x[j].numpy(),np.arange(50)%5)
            np.testing.assert_allclose(logits["mix"],z[j],atol=2e-5)
            self.assertLess(details["max_error"],1.e-12)

    def test_paths(self):
        torch.set_num_threads(1)
        lib = Mosaic(hier=True,M=8,seed=321).library()
        x = torch.randn(4,11,64,generator=torch.Generator().manual_seed(412))
        full,init = start(lib,200,0,8)
        for depth,mix in ((1,False),(2,False),(4,False),(8,False),(8,True)):
            net,sig = start(lib,200,0,depth)
            self.assertEqual(sig,init)
            self.assertTrue(torch.equal(net.body.addr_logits,full.body.addr_logits[:,:depth]))
            self.assertTrue(torch.equal(net.body.route_logits,full.body.route_logits[:,:depth]))
            labels = [list(range(5)) for _ in range(4)]
            blob = packet(net,lib,labels,mix)
            self.assertEqual(len(blob)*8,bits(depth,4))
            rows,flag = restore(blob)
            self.assertEqual(flag,mix)
            z = forward(net,x,mix)
            torch.testing.assert_close(z,forward(net,x,mix,mode="hard"))
            if not mix:
                torch.testing.assert_close(z,net.hard(x))
            for t,row in enumerate(rows):
                logits = predict(compile_graph(row),x[t].numpy())
                if mix:
                    logits = (logits-row["bias"]+x[t].numpy()@row["head"])/np.sqrt(2)+row["bias"]
                np.testing.assert_allclose(logits,z[t].detach().numpy(),atol=2e-5)
        # The skip path carries x, not the output bias. It leaves the address
        # derivative divided by sqrt(2) under the same linear objective.
        params = [net.body.addr_logits,net.body.route_logits]
        plain = torch.autograd.grad(forward(net,x,False).sum(),params)
        residual = torch.autograd.grad(forward(net,x,True).sum(),params)
        for u,v in zip(plain,residual):
            self.assertTrue(torch.isfinite(u).all() and u.abs().sum()>0)
            torch.testing.assert_close(u,v*np.sqrt(2),rtol=2e-5,atol=2e-5)


if __name__=="__main__":
    unittest.main()
