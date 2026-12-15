import copy
import unittest

import torch

from .domain import control,diagnostics
from .packed import pack
from .select import statistics,select
from .switch import encode_map,install,evaluation_data
from types import SimpleNamespace
from unittest.mock import patch
from .test_bank import tiny


class Switching(unittest.TestCase):
    def test_split_boundary(self):
        with patch('mosaic8.bank.switch.datasets',side_effect=lambda args,tok: [('split',args.split)]):
            for split,expected in [('dev','dev'),('test','test.labeled')]:
                args = SimpleNamespace(split=split)
                self.assertEqual(evaluation_data(args,None),{'split':expected})
                self.assertEqual(args.split,split)

    def test_switch_without_bank_copy(self):
        torch.set_num_threads(1)
        torch.manual_seed(43)
        model = tiny()
        inputs = [torch.randn(7,16) for _ in range(3)]
        mapping = select(statistics(model,inputs,8),20,'function')
        r = mapping['routes']
        mixed = control(mapping,mapping,'uniform',12)
        scrambled = control(mapping,dict(routes=mixed),'shuffle',13)
        for key in ['changed','chooser']:
            self.assertEqual(diagnostics(mapping,mixed)[key],diagnostics(mapping,scrambled)[key])
        shared = pack(copy.deepcopy(model),r)
        before = shared.bank.wi.data_ptr()
        out = [l(x) for l,x in zip(shared.encoder.layer,inputs)]
        install(shared,encode_map(mixed,r))
        expected = pack(copy.deepcopy(model),mixed)
        for a,b,x in zip(shared.encoder.layer,expected.encoder.layer,inputs):
            torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
        install(shared,encode_map(r,r))
        self.assertEqual(before,shared.bank.wi.data_ptr())
        for a,p,x in zip(shared.encoder.layer,out,inputs):
            torch.testing.assert_close(a(x),p,rtol=0,atol=0)
        with self.assertRaises(ValueError):
            encode_map(torch.arange(24).view(3,8),r)
        with self.assertRaises(ValueError):
            install(shared,bytes(48))


if __name__=='__main__':
    unittest.main()
