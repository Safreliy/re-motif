import math
import unittest
if __package__:
    from .cohort import BASES, contrasts, control_matrix
    from .inference import MODELS
    from .paired import TRAIN_POSITIONS, check_trace
    from .report import wall_details, wall_exposure, hierarchy_budgets
else:
    from cohort import BASES, contrasts, control_matrix
    from inference import MODELS
    from paired import TRAIN_POSITIONS, check_trace
    from report import wall_details, wall_exposure, hierarchy_budgets


class Budgets(unittest.TestCase):
    def test_control_coverage(self):
        for names,count in [(MODELS,57),(BASES+('c_slow',),11),
                            (BASES[:4]+('two_stage','c_slow'),9)]:
            pairs = list(contrasts(names))
            self.assertEqual(len(set(pairs)),count)
            self.assertEqual(len(pairs),count)
            for model in set(names)-set(BASES[1:]):
                for ref in ('narrow','flat_both','wide','two_stage','tied'):
                    if ref in names:
                        self.assertIn((model,ref),pairs)

    def test_matrix(self):
        seeds = (101,113,127,139,151,163)
        group = {k:{s:dict(nll=math.log(50)) for s in seeds} for k in BASES}
        group['hier_both'][101]['nll'] += 6*math.log(.98)
        refs,rows = control_matrix(group)
        self.assertEqual(refs,('flat_both','narrow','tied','two_stage','wide'))
        self.assertEqual(rows,[['hier_both']+['-2.00']*5])
        group['tied'].pop(163)
        self.assertFalse(control_matrix(group)[1])

    def test_wrap_and_overshoot(self):
        for n,repeated in [(4913,0),(4914,5076),(4915,13268)]:
            tokens = n*8192
            self.assertEqual(max(0,tokens-TRAIN_POSITIONS),repeated)
            dt = 48/(n-.5)
            seconds = n*dt
            before = (n-1)*dt
            cfg = dict(wall_s=48,lr=.0015)
            points = []
            for i in range(n):
                p = i*dt/48
                lr = cfg['lr']*(p/.05 if p<=.05 else .55+.45*math.cos(math.pi*(p-.05)/.95))
                points.append(((i+1)*dt,lr))
            end = dict(step=n,train_s=seconds,prior_step_s=before,tokens=tokens)
            dev = dict(n_tokens=321863,trace=points,overshoot_s=seconds-48,
                       before_last_s=before,repeated_targets=repeated)
            check_trace(dev,end,cfg)
            run = dict(wall=48,curve=[dict(step=n)],tokens=tokens,seconds=seconds,
                       prior_step_s=before,repeated=repeated,overrun_s=seconds-48)
            self.assertIn(f'<td>{repeated}</td>',wall_details({'narrow':run}))
            dev['repeated_targets'] += 1
            with self.assertRaisesRegex(ValueError,'train wrap'):
                check_trace(dev,end,cfg)
            run['prior_step_s'] = 48
            with self.assertRaisesRegex(ValueError,'wall clock'):
                wall_details({'narrow':run})

    def test_wall_exposure(self):
        def sample(n):
            return dict(tokens=n*8192,repeated=max(0,n*8192-TRAIN_POSITIONS),overrun_s=.002)
        html = wall_exposure({'narrow':{101:sample(4095),113:sample(4096),127:sample(4914)}})
        self.assertIn('<td>3</td><td>4095</td><td>4914</td>',html)
        self.assertIn('<td>2</td><td>5076</td><td>2.000</td>',html)
        self.assertEqual(wall_exposure({}),'')

    def test_hierarchy_budgets(self):
        def run(n,ppl):
            return dict(tokens=n*8192,nll=math.log(ppl),data='dev')
        groups = {0:dict(hier_both={101:run(4096,49)},flat_both={101:run(4096,50)}),
                  48:dict(hier_both={101:run(3301,51)},flat_both={})}
        self.assertEqual(hierarchy_budgets(groups),'')
        groups[48]['flat_both'][101] = run(3300,50)
        self.assertIn('<td>-2.000</td><td>+2.000</td><td>3301</td><td>3300</td><td>+1</td>',
                      hierarchy_budgets(groups))
        groups[48]['flat_both'][101]['data'] = 'other'
        with self.assertRaisesRegex(ValueError,'mixed sources'):
            hierarchy_budgets(groups)
