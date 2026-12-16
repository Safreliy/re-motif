import unittest

if __package__:
    from .probes import gradient_record
else:
    from probes import gradient_record


class Gradient(unittest.TestCase):
    def test_anchors(self):
        candidates = [(1,1),(1,9),(1,17),(2,2)]
        grad = dict(parent=1, anchors=[1,17], site=17, median_cos=-.2)
        gradient_record(grad,candidates)
        for change in (dict(site=9), dict(anchors=[1,2]), dict(anchors=[17,17]),
                       dict(parent=2), dict(median_cos=float('nan'))):
            with self.assertRaisesRegex(ValueError, 'gradient anchors'):
                gradient_record({**grad, **change},candidates)

    def test_sites_across_six_seeds(self):
        if __package__:
            from .probes import site_summary, MAIN
        else:
            from probes import site_summary, MAIN
        series = {rule:{s:[(16,.01),(15,-.02)] for s in MAIN}
                  for rule in ('gradient','loss','random')}
        self.assertEqual(site_summary(series)[0],['gradient','6/12','6/12','6/12','-0.02000'])
        series['loss'][101].pop()
        with self.assertRaisesRegex(ValueError,'forks per seed'):
            site_summary(series)
        del series['loss'][101]
        self.assertEqual(site_summary(series),[])
