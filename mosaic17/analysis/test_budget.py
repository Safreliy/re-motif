import unittest
from .budget import account, interaction, match


class TestBudget(unittest.TestCase):
    def test_dense(self):
        dense = account(73425920, [512]*12)
        self.assertEqual(dense['ffn_unique'], 18874368)
        self.assertEqual(dense['active'], dense['unique'])
        bank = account(73425920+12288, [1024]*12, projected=12288)
        self.assertEqual(bank['train_flop']-dense['train_flop'], 6*(18874368+12288))
        with self.assertRaises(ValueError):
            account(73425920, [256]*12)

    def test_match(self):
        self.assertEqual(match([(1, 4), (3, 2)], [(2, 3)])['ppl_ratio'], 1)
        for bad in ([], [(1, 3)], [(1, 2), (1, 3)], [(2, float('nan'))]):
            with self.assertRaises(ValueError):
                match(bad, [(2, 3)])
        self.assertAlmostEqual(interaction(3, 2.9, 2.9, 2.7)['interaction'], -.1)

    def test_selector(self):
        from .ledger import rank, architecture
        self.assertEqual(list(rank({})), [])
        panel = ['modulation:b_'+m for m in ('layer','group','const','pre','post')]
        panel += ['tying:c_'+m for m in ('u','g','d','gu','gd','ud','gud')]
        panel += ['bank:matrix']
        g = {v: (dict(run=v,nll=i,within_1pct=True),[]) for i,v in enumerate(panel)}
        self.assertEqual(next(rank(g))['joint'],'tying:c_u_layer')
        self.assertEqual(architecture('tying:c_u_pre',73425920+13824)['local'],13824)
        self.assertFalse(architecture('tying:c_clone',73425920+4*576*1024)['within_1pct'])

    def test_clone_interaction(self):
        from .ledger import contrasts
        codes = ('c_clone','c_clone_group','c_gud','c_gud_group')
        g = {'tying:'+v:(dict(run=v,tokens=8192,nll=x),[])
             for v,x in zip(codes,(4,3.9,4,3.8))}
        row, = contrasts(g)
        self.assertEqual(row['mode'],'clone_group')
        self.assertAlmostEqual(row['interaction'],-.1)
        g['tying:c_gud'][0]['tokens'] = 4096
        self.assertEqual(list(contrasts(g)),[])

    def test_layer_to_group(self):
        from .ledger import contrasts
        g = {'tying:c_'+v:(dict(run=v,tokens=8192,nll=x),[])
             for v,x in zip(('clone_layer','clone_group','gud_layer','gud_group'),
                            (4,3.9,3.9,3.85))}
        row, = contrasts(g)
        self.assertEqual(row['mode'],'clone_group_vs_layer')
        self.assertAlmostEqual(row['interaction'],.05)

    def test_tuning(self):
        from .ledger import tuned
        g = {}
        for lr in (.0005,.00075,.001):
            for steps in (1024,8192):
                g[170701,steps,lr,0,'same',60] = {
                    v:(dict(run=v,nll=n),[dict(tokens=1,flops=1,seconds=1,nll=n)])
                    for v,n in [('narrow',abs(lr-.00075)),('bank:matrix_gate',lr)]}
        grid,paired = tuned(g)
        self.assertEqual([r['lr'] for r in grid if r['selected']],[.00075,.0005])
        self.assertEqual(len(paired),3)
        del g[170701,8192,.0005,0,'same',60]
        self.assertEqual(tuned(g)[1],[])
        for key,arms in g.items():
            for v,(row,_) in arms.items():
                row['nll'] = 4.0 + int(v=='bank:matrix_gate' and key[2]==.00075)
        grid,_ = tuned(g)
        self.assertEqual([r['lr'] for r in grid if r['selected']],[.00075,.0005])

    def test_additional_checks_use_frozen_lr(self):
        from .ledger import followup
        groups = {}
        for seed,target in [(170701,420),(170702,0),(170703,0)]:
            for lr,v in [(.00075,'narrow'),(.0005,'bank:matrix_gate')]:
                point = dict(tokens=1,flops=1,seconds=421,nll=4)
                groups[seed,8192,lr,target,'same',60]={v:(dict(run=v,**point),[point])}
        repeat,timed = followup(groups)
        self.assertEqual([r['seed'] for r in repeat],[170702]*3)
        self.assertEqual([r['seed'] for r in timed],[170701])
        self.assertEqual(timed[0]['candidate_lr'],.0005)
