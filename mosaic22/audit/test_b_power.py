"""Independent B-FUSED-CONF-01 tests. Use PYTHONPATH=. after merging b_confirm."""
import hashlib
import json
from fractions import Fraction
from math import log, nextafter
from pathlib import Path
import unittest

import numpy as np
from mosaic22.b_confirm import power as b


def inputs():
    rows = []
    for c in (256,2048,8192):
        for i,sid in enumerate(('P01','P03','P05')):
            order = ('target','fused','fused','target') if i!=1 else ('fused','target','target','fused')
            trials = []
            for name in order:
                seconds = 44 if name=='target' else 40
                trials.append(dict(arm=name,wall_s=seconds+1,decode_s=seconds,decoded_tokens=128,ttft_s=0.8))
            rows.append(dict(wall_s=200,elapsed_s=199,observed_arms=trials,tokens=129,
                             stop='fixed',observed_real_eos=False,token_match=True,stage='pilot',
                             test_mode='fixed',source=sid,context_tokens=c,assembly_s=39,jit_s=1))
    return rows


class TestBPower(unittest.TestCase):
    def setUp(self):
        raw = Path(b.__file__).with_name('protocol.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         '2c4c4a421bbf759d8a257d2180fd6407e5f1d0bbbcc8a674eabd67c2fa1f8ec4')
        self.protocol = json.loads(raw)

    def simulate(self, available=5700, eos=True):
        return b.power(inputs(),3000,available,120,{256:[40],2048:[48],8192:[56]},
                       self.protocol,eos,'0'*64)

    def test_equal_44_40_and_startup(self):
        report = self.simulate()
        self.assertEqual(report['selected_sources'],6)
        self.assertEqual(report['per_source_reserved_s'],1.25*(3*200+40+48+56))
        self.assertEqual(len(report['by_size']),7)
        for n,r in enumerate(report['by_size'],6):
            self.assertEqual(r['sources'],n)
            self.assertEqual(r['eta_s'],120+n*930)
            self.assertEqual((r['detection_power'],r['joint_throughput_power']),(1,1))

    def test_no_eos_and_short_budget(self):
        self.assertEqual(self.simulate(5699)['selected_sources'],0)
        self.assertEqual(self.simulate(eos=False)['selected_sources'],0)
        with self.assertRaises(ValueError):
            self.simulate(15001)

    def test_exact_sign_per_cell(self):
        # The alternative is recentered at log(1.10). A balanced count is
        # exactly on the threshold for any three source effects.
        x = log(44/40)
        profiles = [[x,x,x], [log(42/40),x,log(45/40)],
                    [nextafter(x,0),x,nextafter(x,1)]]
        for n in (6,9,12):
            counts = np.asarray([(a,j,n-a-j) for a in range(n+1) for j in range(n-a+1)])
            for data in profiles:
                exact = [Fraction.from_float(v) for v in data]
                signs = []
                for cell in counts.tolist():
                    delta = sum((3*k-n)*v for k,v in zip(cell,exact,strict=True))
                    signs.append((delta>0)-(delta<0))
                observed = b.centered_log_contrast(counts,np.asarray(data),n)
                self.assertEqual(np.sign(observed).tolist(),signs)
                self.assertEqual(observed[(counts==n//3).all(axis=1)].item(),0)
                if data==profiles[-1]:
                    self.assertEqual(set(signs),{-1,0,1})


if __name__=='__main__':
    unittest.main()
