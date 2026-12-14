"""Test bit-exact addresses and dequantized values for odd and even alphabets."""
import unittest
from itertools import product
import numpy as np
if __package__:
    from .export_quant import qpack,qunpack,qcount
    from .test_export import fixture
else:
    from export_quant import qpack,qunpack,qcount
    from test_export import fixture


class QStorage(unittest.TestCase):
    def test_budgets(self):
        for h,r,k,b,a in product([False,True],["fixed","learned"],[16,19],[2,4,8,32],[2,4,8,32]):
            d=fixture(k=k,route=r,hier=h,w=20,l=3)
            second=dict(d,bias=np.zeros(5),head=-d["head"])
            blob=qpack([d,second],b,a)
            self.assertEqual(len(blob)*8,qcount(d,2,b,a)["total"])
            for decoded,src in zip(qunpack(blob),[d,second]):
                for field in ["indices","routes"]+(["defs"] if h else []):
                    np.testing.assert_array_equal(decoded[field],src[field])
                for field,bits in [("head",a),("bias",a),("bank",b)]:
                    array=np.asarray(src[field],np.float32)
                    if bits!=32:
                        q=2**(bits-1)-1
                        scale=max(np.float32(1e-12),abs(array).max())/np.float32(q)
                        array=np.clip(np.round(array/scale),-q,q)*scale
                    np.testing.assert_array_equal(decoded[field],array)

    def test_invalid(self):
        d=fixture()
        blob=qpack([d])
        with self.assertRaises(ValueError):
            qunpack(blob[:-1])
        with self.assertRaises(ValueError):
            qpack([d],bank=3)


if __name__=="__main__":
    unittest.main()
