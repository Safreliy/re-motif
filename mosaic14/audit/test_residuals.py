import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .residuals import verify, residual_section, MAIN
    from .test_campaign import scores
    from .test_cohort import sample
    from .report import table
else:
    from residuals import verify, residual_section, MAIN
    from test_campaign import scores
    from test_cohort import sample
    from report import table


def fixture(seed,norm):
    run = sample('hier',seed,.0015,3)
    run['config']['model']['stage_norm'] = norm
    base = scores(321863,3,60)
    run['docs'] = base['docs']
    layer = dict(residual=.5,x=.3,a=.4,inner=.7,b=.6,grad_residual=.001,
                 grad_a=.002,grad_b=.003,mean_energy_fraction=.03)
    depth = dict(doc_ids=list(range(32)),n_tokens=8192,nll=3.,grad_ratio=1.,layers=[layer]*6)
    probe = dict(config=run['config'],split='dev',version=1,checkpoint_sha256='a'*64,
                 data_sha256=run['data'],depth=depth,
                 rows=dict(original=base,swap_norm=scores(321863,3.01,60),
                           remove_skip=scores(321863,3.05,60)))
    return run,probe


class Residuals(unittest.TestCase):
    def test_campaign(self):
        data,probes = {},{}
        for seed in MAIN:
            for model,norm in [('hier_both','rms'),('a_layer_norm','layer')]:
                key = f'{model}_{seed}'
                data[key],probes[key] = fixture(seed,norm)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'a_probe.json').write_text(json.dumps(probes))
            result = residual_section(root,data,table,None)
            self.assertEqual(result.count('6/6'),4)
            self.assertIn('8192 целей',result)
            (root/key).mkdir()
            (root/key/'restored.json').write_text(json.dumps(dict(name=key,checkpoint_sha256='b'*64)))
            with self.assertRaisesRegex(ValueError,'restored checkpoint'):
                residual_section(root,data,table,None)

    def test_wrong_docs(self):
        run,probe = fixture(101,'rms')
        probe['depth']['doc_ids'][0] = 56
        with self.assertRaisesRegex(ValueError,'A depth windows'):
            verify(probe,run,'rms')
