from copy import deepcopy
import unittest

if __package__:
    from .graphs import verify
else:
    from graphs import verify


class Graphs(unittest.TestCase):
    def setUp(self):
        routes = [list(range(i, i+4)) for i in range(0,24,4)]
        grammar = dict(parallel=[[i,i+1] for i in range(0,24,2)],
                       sequential=[[i,i+1] for i in range(0,12,2)],
                       roots=list(range(6)), sequence_uses=[1]*6, parallel_uses=[1]*12)
        model = dict(kind='two_stage', stage_skip=True, stage_scale='dense')
        graph = dict(**model, routes=routes, stages=2, grammar=grammar)
        self.start = dict(config=dict(model=model), routes=routes, graph=graph)
        self.end = deepcopy(self.start)
        verify(self.start, self.end)

    def test_reused_address(self):
        self.end['graph']['grammar']['parallel'][1][0] = 0
        self.end['routes'][0][2] = 0
        with self.assertRaisesRegex(ValueError, 'конфигурации'):
            verify(self.start, self.end)

    def test_config(self):
        del self.end['graph']['stage_skip']
        with self.assertRaisesRegex(ValueError, 'stage_skip'):
            verify(self.start, self.end)

    def test_frequency(self):
        self.end['graph']['grammar']['parallel_uses'][0] = 2
        with self.assertRaisesRegex(ValueError, 'parallel_uses'):
            verify(self.start, self.end)

    def test_negative_index(self):
        self.end['graph']['grammar']['roots'][-1] = -1
        with self.assertRaisesRegex(ValueError, 'индекс'):
            verify(self.start, self.end)

    def test_replay_map(self):
        if __package__:
            from .graphs import REFERENCE
        else:
            from graphs import REFERENCE
        base = REFERENCE['hier']['routes']
        options = dict(mode='fixed',warmup=64,interval=128,margin=.05,freeze=2048)
        model = dict(kind='adaptive',stage_skip=True,stage_scale='dense')
        routes = [[i]+c[2:] for i,c in zip([0,4,0,4,1,5],base)]
        graph = dict(**model,**options,candidates=base,routes=routes)
        event = dict(config=dict(model=dict(model,options=options)),graph=graph,routes=routes)
        with self.assertRaisesRegex(ValueError,'карта C'):
            verify(event,deepcopy(event))
        options['replay223'] = True
        verify(event,deepcopy(event))
        options['margin'] = .1
        with self.assertRaisesRegex(ValueError,'расписание C'):
            verify(event,deepcopy(event))
