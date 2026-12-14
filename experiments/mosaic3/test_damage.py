"""Checks for static perturbations and native evaluation. A C++17 compiler is needed."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch

if __package__:
    from . import damage, reference
    from .model import Mosaic
else:
    import damage, reference
    from model import Mosaic


class Interventions(unittest.TestCase):
    def test_masks(self):
        routes = np.arange(5*64).reshape(5,64)%4
        routes[0] = 0
        routes[1] = 2
        routes[2,:17] = 2
        draws = list(damage.damaged(routes,12,100,0,1))
        self.assertEqual(len(draws),12)
        previous = {}
        counts = {}
        for name,mod,n in draws:
            mask = routes!=mod
            which = name.rstrip("0123456789")
            f = int(name[len(which):])
            self.assertEqual(n,mask.sum())
            self.assertTrue(np.all((mod>=0)&(mod<=3)))
            if which in previous:
                self.assertTrue(np.all(mask[previous[which]]))
            previous[which] = mask
            expected = 64 if which=="all" else (routes>=2).sum(1)
            self.assertTrue(np.all(mask.sum(1)==np.floor(expected*f/100+.5)))
            if which=="bridges":
                self.assertTrue(np.all(routes[mask]>=2))
                counts[f] = mask.sum(1)
            if which=="matched":
                np.testing.assert_array_equal(mask.sum(1),counts[f])
        for (_,a,_),(_,b,_) in zip(draws,damage.damaged(routes,12,100,0,1)):
            np.testing.assert_array_equal(a,b)

    def test_quant(self):
        x = torch.tensor([0.,.5,-.5,.5001,-.7,1.,-1.])
        for n in (2,4,8):
            q = (1<<(n-1))-1
            for v in (x,x*0,torch.arange(-143,144)*.0037):
                scale = v.abs().max().clamp_min(1.e-12)/q
                z = (v/scale).round().clamp(-q,q)*scale
                np.testing.assert_array_equal(damage.quant(v.numpy(),n),z.numpy())
        obj = Mosaic(W=64,L=4,hier=True,route="learned").export()
        for n in (2,4,8):
            _,price = damage.quantized(obj,n,"both")
            self.assertEqual(price[0],256+512+32+32*n)
            raw = 40+256*7+64+325*n
            self.assertEqual(price[1],(raw+7)//8*8)

    def test_sparse(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(__file__).with_name("hard_cpu.cpp")
            so = Path(tmp)/"hard_cpu.so"
            subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-ffast-math",
                            "-march=native","-shared","-fPIC",str(src),"-o",str(so)],check=True)
            rng = np.random.default_rng(711)
            for l in (1,4,7):
                for h in (False,True):
                    net = Mosaic(L=l,hier=h,route="learned").export()
                    for n in (1,15,32,500):
                        x = rng.normal(size=(n,64))
                        native = damage.Static(so,net,x)
                        for k in (2,4,8):
                            q,_ = damage.quantized(net,k,"both")
                            native.compile_weights(q)
                            expected = reference.infer(q,x)
                            np.testing.assert_allclose(native(),expected,atol=1.e-10,rtol=1.e-10)
                            np.testing.assert_allclose(native(),expected,atol=1.e-10,rtol=1.e-10)
                        native.compile_weights(net)
                        for key,r,_ in damage.damaged(np.array(net["routes"]),12,100,0,1):
                            mod = dict(net,routes=r)
                            native.compile_routes(mod)
                            expected = reference.infer(mod,x)
                            np.testing.assert_allclose(native(),expected,atol=1.e-10,rtol=1.e-10)


if __name__ == "__main__":
    unittest.main()
