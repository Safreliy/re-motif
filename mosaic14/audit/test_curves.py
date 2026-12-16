import math
import unittest
if __package__:
    from .curves import trajectory, hierarchy_path, ab_path, first_hits
else:
    from curves import trajectory, hierarchy_path, ab_path, first_hits


def run(ppl,t):
    return dict(data='dev',config={'batch':32},seq=256,wall=0,
                docs=[dict(id=0,n_tokens=10),dict(id=1,n_tokens=10)],curve=[dict(step=1024,tokens=8388608,seconds=t,ppl=ppl)])


class Trajectory(unittest.TestCase):
    def test_shared_only(self):
        data = dict(a={101:run(40,11),113:run(90,13),127:run(1000,900)},
                    b={101:run(60,15),113:run(60,14)})
        seeds,series = trajectory(data,('a','b'))
        self.assertEqual(seeds,[101,113])
        self.assertAlmostEqual(series['a'][0]['ppl'],60)
        self.assertEqual(series['a'][0]['seconds'],12)
        self.assertEqual(trajectory(data,('a','c')),([],{}))

    def test_different_schedule(self):
        data = dict(a={101:run(40,11)},b={101:run(60,14)})
        data['a'][101]['curve'][0]['step']-=1
        with self.assertRaises(ValueError):
            trajectory(data,('a','b'))

    def test_path_and_article_identity(self):
        data = dict(hier_both={101:run(40,11),113:run(60,13)},flat_both={101:run(50,14)})
        result = hierarchy_path(data,lambda header,rows: str(rows))
        self.assertIn('-20.000',result)
        self.assertNotIn('113',result)
        data['flat_both'][101]['docs'].reverse()
        with self.assertRaisesRegex(ValueError,'trajectory conditions'):
            hierarchy_path(data,lambda header,rows: str(rows))

    def test_ab_same_seeds_and_strict_document_wins(self):
        data = {}
        for name, losses in [('hier_both',(30.,32.)),('a_layer_norm',(29.,32.)),('b_mixed',(31.,34.))]:
            row = run(math.exp(sum(losses)/20),11)
            for doc,loss in zip(row['docs'],losses):
                doc['nll_sum'] = loss
            data[name] = {101:row}
        data['hier_both'][113] = run(50,11)
        result = ab_path(data,lambda header,rows:str(rows))
        self.assertIn("[101, 'a_layer_norm', '-4.877', '1/2']", result)
        self.assertIn("[101, 'b_mixed', '+16.183', '0/2']", result)
        self.assertNotIn('113',result)

    def test_first_hit_and_censoring(self):
        a,b = run(50,12),run(50.0001,15)
        a['target_s'],b['target_s'] = 12,None
        a['curve'].append(dict(step=2048,ppl=52,seconds=24))
        group = {'a':{101:a,127:b}}
        html = first_hits(group,(101,113,127),lambda h,r:str(r))
        self.assertIn("'12.00 / 1024', '—', '> 15.00', '1/2'",html)
        with self.assertRaisesRegex(ValueError,'schedule'):
            first_hits(group,(101,),str,True)
        b['target_s'] = 15
        with self.assertRaisesRegex(ValueError,'observation'):
            first_hits(group,(127,),str)
