import unittest
if __package__:
    from .reserve_plan import aligned_releases, order, validate, STOP, expected_plan, MAIN, COMBO
else:
    from reserve_plan import aligned_releases, order, validate, STOP, expected_plan, MAIN, COMBO


class ReservePlan(unittest.TestCase):
    def test_slots(self):
        self.assertEqual(order(64),[])
        self.assertEqual(order(194),['extra_combo_101','extra_combo_113'])
        self.assertEqual(order(195)[1:],['extra_c_balanced_101','extra_c_replay_101'])
        self.assertEqual(order(390)[4:],['extra_c_replay_113','extra_c_balanced_113'])
        self.assertEqual(order(17*65)[-2:],['extra_combo_163','extra_b_aligned_101'])
        self.assertEqual(order(24*65)[-1],'extra_b_aligned_163')

    def test_rejections(self):
        r=dict(budget_s=195,delay_s=12,utc_epoch=STOP-207,ids=order(195))
        self.assertEqual(validate(r),r['ids'])
        with self.assertRaisesRegex(ValueError,'deadline'):
            validate(dict(r,utc_epoch=STOP-180))
        with self.assertRaisesRegex(ValueError,'order'):
            validate(dict(r,ids=r['ids'][::-1]))
        with self.assertRaisesRegex(ValueError,'grid budget'):
            validate(dict(r,budget_s=129),True)

    def test_aligned_releases(self):
        init = dict(ids=order(1170),budget_s=1170,delay_s=10,utc_epoch=STOP-1181)
        batch = dict(ids=order(1560)[18:20],budget_s=130,delay_s=2,utc_epoch=STOP-133)
        events = [[STOP-131,'start',batch['ids'][0]]]
        self.assertEqual(aligned_releases(init,[batch],events)['started'],batch['ids'][:1])
        for bad in (dict(batch,budget_s=129),dict(batch,ids=batch['ids'][::-1]),
                    dict(batch,utc_epoch=STOP-120)):
            with self.assertRaises(ValueError):
                aligned_releases(init,[bad],events)
        with self.assertRaisesRegex(ValueError,'sequence'):
            aligned_releases(init,[batch,batch],events)
        with self.assertRaisesRegex(ValueError,'starts'):
            aligned_releases(init,[batch],events*2)

    def test_rebuild(self):
        dev = {}
        for name in (*COMBO,'c_fixed'):
            for seed in (*MAIN,197):
                config = dict(seed=seed,lr=.0015,save=seed!=197,
                              model=dict(kind=name,options=dict(mode='fixed')))
                key = f'{name}_{seed}' + ('_0.0015' if seed==197 else '')
                dev[key] = dict(seed=seed,seq=256,wall=0,tokens=4096*8192,
                                docs=[dict(id=0,n_tokens=100)],data='dev',config=config,
                                sha256=key,nll=3 if name=='evo_loss' else 4)
        result = expected_plan(dev)
        self.assertEqual(result['winner'],'evo_loss')
        self.assertEqual(result['sources']['b_mixed']['entries'][1]['metrics_sha256'],'b_mixed_113')
        self.assertEqual(result['groups'][1][1][0],'extra_c_replay_113')
        self.assertTrue(result['groups'][1][1][1]['model']['options']['replay223'])
        self.assertEqual(result['groups'][0][1][1]['model']['options']['mode'],'balanced')
        self.assertEqual(result['groups'][0][0][1]['model']['stage_norm'],'layer')
        self.assertTrue(result['aligned']['extra_b_aligned_151']['model']['options']['align_channels'])
        self.assertEqual(dev['c_fixed_113']['config']['model']['options'],{'mode':'fixed'})
        self.assertNotIn('stage_norm',dev['evo_loss_197_0.0015']['config']['model'])
