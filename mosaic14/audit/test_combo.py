import unittest

if __package__:
    from .extra import combo_selection, COMBO, MAIN
    from .extra import combo_grid, combo_section
    from .test_cohort import sample
else:
    from extra import combo_selection, COMBO, MAIN
    from extra import combo_grid, combo_section
    from test_cohort import sample


class Combo(unittest.TestCase):
    def setUp(self):
        self.group = {m:{s:dict(seed=s,seq=256,wall=0,tokens=4096*8192,data='dev',
                                docs=[dict(id=0,n_tokens=100)],nll=4.)
                         for s in MAIN} for m in COMBO}
        self.dev = {f'{m}_{s}':r for m,g in self.group.items() for s,r in g.items()}

    def test_complete(self):
        self.dev['extra_evo_loss_101'] = dict(nll=0)
        self.assertEqual(combo_selection(self.dev,self.group)[0],'b_mixed')
        self.dev['evo_gradient_163']['nll'] = 3.4
        winner, means = combo_selection(self.dev,self.group)
        self.assertEqual(winner,'evo_gradient')
        self.assertAlmostEqual(means[winner],3.9)
        self.dev.pop('evo_random_151')
        self.assertIsNone(combo_selection(self.dev,self.group))

    def test_mismatch(self):
        self.dev['b_mixed_101']['data'] = 'sealed'
        with self.assertRaisesRegex(ValueError,'combo documents'):
            combo_selection(self.dev,self.group)
        self.dev['b_mixed_101']['wall'] = 48
        with self.assertRaisesRegex(ValueError,'combo source'):
            combo_selection(self.dev,self.group)

    def test_reserve(self):
        def make(seed,lr):
            run = sample('b_mixed',seed,lr,4-lr)
            run['docs'][0]['id'] = 0
            run['config'].update(save=False)
            run['config']['model']['stage_norm'] = 'layer'
            return run
        data = {'b_mixed_197_0.0015':make(197,.0015)}
        data['b_mixed_197_0.0015']['config']['model']['stage_norm'] = 'none'
        data['extra_combo_197_0.0015'] = make(197,.0015)
        data['extra_combo_101'] = make(101,.0015)
        with self.assertRaisesRegex(ValueError,'selected LR'):
            combo_grid(data,'b_mixed')
        data['extra_combo_197_0.003'] = make(197,.003)
        with self.assertRaisesRegex(ValueError,'selected LR'):
            combo_grid(data,'b_mixed')
        group = {m:{s:make(s,.0015) for s in MAIN} for m in (*COMBO,'hier_both','a_layer_norm')}
        for seed in MAIN:
            data[f'extra_combo_{seed}'] = make(seed,.003)
        data.update({f'{m}_{s}':r for m,g in group.items() for s,r in g.items()})
        self.assertIn('a_layer_norm',combo_section(data,group,lambda h,r:str(r)))
        data['extra_combo_197_0.003']['config']['model']['stage_norm'] = 'none'
        with self.assertRaisesRegex(ValueError,'grid config'):
            combo_grid(data,'b_mixed')
