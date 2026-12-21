"""Synthetic terminal reconciliation, role separation, grading and denominators."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from main_score import ARMS, CAPS, N, ORDER, PROTOCOL, collect, digest, names, run, tokhash


class Numeric:
    def decode(self, ids, skip_special_tokens):
        return ''.join(chr(i) for i in ids)


def encode(data):
    return json.dumps(data).encode()


class MainScore(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.approved={}
        self.refs={}
        for arm,domain in ORDER:
            name=f'Q-main-generation-{arm}-{domain}'
            base=self.root/name
            base.mkdir()
            jobs=[]
            for i,k in enumerate(names(domain)):
                req=dict(case_id=k,input_ids=[i+1,19],input_sha256=tokhash([i+1,19]),render_sha256='2'*64)
                self.refs[k]=(req,dict(domain=domain,expected='3',tables=['t'],fixtures=['a','b']))
                jobs.append(dict(req,mode='main',model_arm=arm,cap=CAPS[domain],domain=domain,
                                 phase='generation',open=False))
            common=dict(stage='main',package_id=name,protocol_sha256=PROTOCOL,timeout_s=180,profile_sha256='1'*64)
            plan=encode(dict(common,tasks=jobs,planned_tasks=N,required_tokens=CAPS[domain],
                             q_phase='generation',q_domain=domain,q_model_arm=arm,startup_s=120,series_s=8400))
            (self.root/f'manifest-{arm}-{domain}.json').write_bytes(plan)
            self.approved[name]=digest(plan)
            end=dict(common,plan_sha256=digest(plan),receipts=[],missing=[],timeouts=[],status='complete')
            for i,t in enumerate(jobs):
                if (arm,domain,i)==('dp6','documents',29):
                    end.update(missing=[t['case_id']],status='stopped')
                    break
                out=[51,248046] if arm==ARMS[1] else [52,248046]
                row=dict(case_id=t['case_id'],input_sha256=t['input_sha256'],stop='eos',
                         measurement='confirmed_quality_generation',case_mode='main',model_arm=arm,
                         domain=domain,output_ids=out,output_token_sha256=tokhash(out),tokens=2,
                         terminal_eos_id=248046,ttft_s=1.,decode_s=1.,model_elapsed_s=2.,step_s=[1.],
                         wall_s=2.2,elapsed_s=2.1,decoded_tokens=1,max_new_tokens=CAPS[domain],
                         input_token_match=True,text=chr(out[0]))
                if (arm,domain,i)==('shared2001','python',28):
                    row.update(stop='timeout',wall_s=180.2)
                    end.update(timeouts=[t['case_id']],status='incomplete')
                raw=encode(dict(row=row,plan_sha256=digest(plan)))
                (base/f'case-{i:05d}.json').write_bytes(raw)
                end['receipts'].append(digest(raw))
            (base/'terminal.json').write_bytes(encode(end))
        (self.root/'approved').write_bytes(encode(self.approved))

    def test_numeric(self):
        # SQL sandbox has separate fixture tests. No SQL or real texts here.
        with patch('main_score.references',return_value=self.refs),patch('main_score.tokenizer',return_value=Numeric()):
            result=run(None,self.root,self.root/'approved',self.root,self.root)
        self.assertEqual(len(result['rows']),179)
        self.assertEqual(len(result['domains']['python']['paired_finished']),29)
        self.assertEqual(result['domains']['python']['shared2001']['success_per_planned'],29/30)
        self.assertEqual(result['domains']['python']['shared2001']['timeouts'],1)
        self.assertEqual(len(result['domains']['documents']['dp6']['missing']),1)
        self.assertEqual(result['equal_weight_macro_completed_pairs']['strict']['ci95'],[2/3,2/3])
        self.assertFalse(any(set(r)&{'text','output_ids','input_ids','target_ids'} for r in result['rows']))

    def test_closed_until_reconciled(self):
        path=self.root/'Q-main-generation-dp6-documents'/'case-00028.json'
        path.write_bytes(path.read_bytes()+b' ')
        with patch('main_score.references') as read_labels,self.assertRaisesRegex(ValueError,'case seal'):
            run(None,self.root,self.root/'approved',self.root,self.root)
        read_labels.assert_not_called()

    def test_timeout_cannot_count_as_complete(self):
        base=self.root/'Q-main-generation-shared2001-python'
        path=base/'terminal.json'
        path.write_bytes(encode(dict(json.loads(path.read_bytes()),status='complete')))
        with self.assertRaisesRegex(ValueError,'terminal census'):
            collect((self.root/'manifest-shared2001-python.json').read_bytes(),base,
                    'shared2001','python',self.approved)


if __name__=='__main__':
    unittest.main()
