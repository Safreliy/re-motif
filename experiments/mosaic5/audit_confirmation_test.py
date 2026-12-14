"""Small synthetic q01 coverage test. No images, official labels or GPU jobs."""
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from audit_confirmation import coverage
from stats_results import MAIN, summarize


class ConfirmationTest(unittest.TestCase):
    def fixture(self,root):
        for folder in ('q01','a27','b11'):
            (root/folder).mkdir()
        q=np.arange(500)
        support=q+2000
        mock={'tasks':{t:{'confirm':q.reshape(5,100).tolist()} for t in ('c10','c11')}}
        cells={m:{} for m in MAIN.values()}
        for i,m in enumerate(MAIN):
            for t,b,r in product(('c10','c11'),range(5),range(3)):
                key=(t,b,r)
                name=f"{m}_{t}_100_{b}_{r}"
                hit=q<100+i*10+b+r
                pred=(q//100+~hit)%5
                job=dict(split='confirm',n=len(q),task=t,bank=b,support=r,k=100,
                         correct=int(hit.sum()),map_sha='a'*64,sampled_sha='b'*64,
                         head_sha='c'*64,aug_sha='d'*64)
                cells[MAIN[m]][key]=dict(job=job,hit=hit,pred=pred)
                hist=np.array([b,r],dtype=np.uint8)
                (root/'q01'/(name+'.json')).write_text(json.dumps(job))
                np.savez(root/'q01'/(name+'.npz'),route_history=hist,example_id=q,
                         support_id=support,logits=np.eye(5)[pred])
                if b<3:
                    stem=('b11/'+name if i>=2 else 'a27/'+m+'_modal_'+name[len(m)+1:])
                    (root/(stem+'.json')).write_text(json.dumps(dict(job,split='validation',n=750)))
                    np.savez(root/(stem+'.npz'),support_id=support,route_history=hist,
                             example_id=np.arange(750)+500)
        return mock,summarize(cells,('c10','c11'),100,confirm=True)

    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            mock,result=self.fixture(root)
            with patch('audit_confirmation.manifest',return_value=mock):
                out=coverage(root,result)
                self.assertEqual(out['shared_maps'],72)
                self.assertEqual(out['paired_supports'],120)
                self.assertEqual(out['new_seeds']['jobs'],48)
                self.assertEqual(out['reused_seeds']['jobs'],72)
                self.assertEqual(out['all']['jobs'],120)
                self.assertEqual(out['all']['effects_pp']['growth_spatial'],2.)
                self.assertEqual(out['all']['effects_pp']['interaction'],0.)
                self.assertEqual(out['new_seeds']['n_per_method'],6000)
                case=root/'a27/static_modal_c10_100_0_0.json'
                job=json.loads(case.read_bytes())
                case.write_text(json.dumps(dict(job,map_sha='0'*64)))
                with self.assertRaisesRegex(ValueError,'map_sha replay'):
                    coverage(root,result)


if __name__=='__main__':
    unittest.main()
