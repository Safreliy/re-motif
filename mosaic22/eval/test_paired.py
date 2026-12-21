import unittest
from paired import CONTEXTS,summarize,tokhash

class Timing(unittest.TestCase):
    def setUp(self):
        self.rows=[]
        self.sources=[]
        for i in range(6):
            key=f'S{i+1:02d}'
            self.sources.append(dict(id=key,token_sha256={str(c):tokhash([i,c]) for c in CONTEXTS}))
            for j in range(3):
                c=CONTEXTS[(j+i)%3]
                for arm in (['target','D','D','target'] if not i%2 else ['D','target','target','D']):
                    self.rows.append(dict(source=key,context=c,arm=arm,ttft_s=2,
                         input_sha256=tokhash([i,c]),output_token_sha256=tokhash([3]*129),
                         output_ids=[3]*129,stop='fixed',decode_s=12 if arm=='target' else 10))
    def test_schedule(self):
        s=summarize(self.rows,self.sources,'D')
        self.assertAlmostEqual(s['lift'],.2)
        self.assertTrue(s['timing_pass'])
        self.assertRaises(ValueError,summarize,self.rows[:-1],self.sources,'D')
        self.rows[1]['output_ids'][12]=248046
        self.rows[1]['output_token_sha256']=tokhash(self.rows[1]['output_ids'])
        self.assertRaises(ValueError,summarize,self.rows,self.sources,'D')
    def test_ttft(self):
        self.rows[2]['ttft_s']=12
        self.assertFalse(summarize(self.rows,self.sources,'D')['timing_pass'])

if __name__=='__main__':
    unittest.main()
