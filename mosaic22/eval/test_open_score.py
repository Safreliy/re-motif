"""Tests for missing, incomplete, capped and EOS-terminated Q-open records."""
import unittest
from open_score import ARMS,CAPS,evaluate,summarize,tokhash


class Numeric:
    def decode(self, ids, skip_special_tokens):
        return ''.join(chr(i) for i in ids)


class Quality(unittest.TestCase):
    def setUp(self):
        self.req=dict(case_id='open-python-01',input_sha256='0'*64)
        self.ref=dict(domain='python',expected='3')
        self.row=dict(case_id=self.req['case_id'],input_sha256='0'*64,case_mode='pilot',
                      measurement='open_quality_generation',model_arm='dp6',domain='python',
                      max_new_tokens=64,stop='eos',terminal_eos_id=248046,ttft_s=1.,decode_s=1.,
                      model_elapsed_s=2.,elapsed_s=2.,wall_s=2.1,input_token_match=True)

    def evaluate(self,ids):
        text=Numeric().decode(ids[:-1] if self.row['stop']=='eos' else ids,False)
        row=dict(self.row,output_ids=ids,output_token_sha256=tokhash(ids),tokens=len(ids),
                 decoded_tokens=len(ids)-1,step_s=[1.]*(len(ids)-1),text=text)
        return evaluate(row,self.req,self.ref,Numeric(),None,'dp6')

    def test_exact(self):
        self.assertTrue(self.evaluate([51,248046])['strict'])
        row=self.evaluate([51,10,52,248046])
        self.assertFalse(row['strict'])
        self.assertTrue(row['extracted'])
        self.assertTrue(self.evaluate([248046])['empty'])

    def test_exclude_short_and_invalid_eos(self):
        for ids in ([51,248044],[248044,51,248046],[51]):
            with self.assertRaises(ValueError):
                self.evaluate(ids)
        self.row['case_mode']='short'
        with self.assertRaises(ValueError):
            self.evaluate([51,248046])

    def test_cap(self):
        self.row.update(stop='token_limit',terminal_eos_id=None)
        with self.assertRaises(ValueError):
            self.evaluate([51])
        self.assertTrue(self.evaluate([51]*64)['completed'])

    def test_missing_and_timeout(self):
        refs={f'open-{domain}-{i:02}':(None,dict(domain=domain)) for domain in CAPS for i in (1,2,3)}
        done=self.evaluate([51,248046])
        self.row.update(stop='timeout',wall_s=180.1)
        timed=self.evaluate([])
        self.assertNotIn('strict',timed)
        report=summarize(refs,{(ARMS[0],self.req['case_id']):done,
                               (ARMS[1],self.req['case_id']):timed})['python']
        self.assertEqual(report['dp6']['success_per_planned'],1/3)
        self.assertEqual(report['shared2001']['timeouts'],1)
        self.assertEqual(len(report['shared2001']['missing']),2)
        self.assertEqual(report['paired_finished'],[])
        self.assertIsNone(report['shared_minus_dp6']['strict'])


if __name__=='__main__':
    unittest.main()
