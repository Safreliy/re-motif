import unittest

if __package__:
    from .capacity import estimate, verify, relative_costs
else:
    from capacity import estimate, verify, relative_costs


class Capacity(unittest.TestCase):
    def test_equal_params(self):
        models = [estimate(dict(kind=k,hidden=h),256)
                  for k,h in [('dense',256),('hier',768),('adaptive',768),('tied',768)]]
        self.assertEqual({m['params'] for m in models},{3804416})
        self.assertEqual([m['calls'] for m in models],[6,24,18,6])
        self.assertEqual([m['flops_per_token'] for m in models],
                         [8391680,13110272,11340800,13110272])
        self.assertEqual(estimate(dict(kind='evolution'),256)['params'],4099328)

    def test_scale(self):
        large = estimate(dict(kind='adaptive',d=384,hidden=1152),512)
        self.assertEqual(large['params'],7771008)
        self.assertEqual(large['buffers'],448)
        self.assertEqual(large['flops_per_token'],24531456)

    def test_relative_costs(self):
        budgets = {}
        for prefix,d,seq in [('',256,256),('large_',384,512)]:
            for name,kind in [('hier_both','hier'),('c_slow','adaptive'),('narrow','dense'),('wide','dense')]:
                budgets[prefix+name] = estimate(dict(kind=kind,d=d,hidden=d if name=='narrow' else d*3),seq)
        def render():
            return relative_costs(budgets,lambda h,rows:str(rows))
        self.assertIn('d256 · 256',render())
        self.assertIn('d384 · 512',render())
        self.assertIn('-38,28',render())
        self.assertIn('-40,59',render())
        del budgets['large_narrow']
        self.assertNotIn('d384 · 512',render())

    def test_missing_buffers(self):
        model = dict(kind='adaptive')
        budget = estimate(model,256)
        budget['bytes'] -= 448
        with self.assertRaisesRegex(ValueError,'budget bytes'):
            verify(dict(config=dict(model=model),seq=256,budget=budget))
