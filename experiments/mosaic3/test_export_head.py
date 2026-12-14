"""NMH hand-checked wire-format tests, without reading image data."""
import unittest
import numpy as np
from export_head import pack,unpack,size


def sample():
    return dict(class_ids=list(range(200,205)),
                head=np.resize(np.arange(-7,8,dtype="f4"),(64,5))*.5,
                bias=np.array([-7,7,0,2,-2],dtype="f4")*.125)


class TestHead(unittest.TestCase):
    def test_full_price(self):
        for b,total in ((32,[10696,167296,1044256]),(4,[1664,22784,141056])):
            for n,target in zip((1,16,100),total):
                items=[sample() for _ in range(n)]
                blob=pack(items,b)
                self.assertEqual(size(n,b)*8,target)
                self.assertEqual(len(blob)*8,target)
                self.assertEqual(len(unpack(blob)),n)
                self.assertEqual(pack(unpack(blob),b),blob)

    def test_codes_and_orientation(self):
        item=sample()
        blob=pack([item],4)
        self.assertEqual(blob[32:37],bytes(range(200,205)))
        self.assertEqual(blob[37:45],bytes.fromhex("0000003f0000003e"))
        self.assertEqual(blob[45:49],bytes.fromhex("10325476"))
        self.assertEqual(blob[-3:],bytes.fromhex("e09705"))
        for key,a in item.items():
            np.testing.assert_array_equal(a,unpack(blob)[0][key])

    def test_reject(self):
        blob=pack([sample()],4)
        for bad in (blob[:-1],blob+bytes(1),blob[:32],blob[:-1]+bytes([16]),
                    blob[:-1]+bytes([15]),b"bad"+blob[3:]):
            with self.assertRaises(ValueError):unpack(bad)
        bad=sample()
        bad["head"][0,0]=np.nan
        with self.assertRaises(ValueError):pack([bad],4)


if __name__=="__main__":
    unittest.main()
