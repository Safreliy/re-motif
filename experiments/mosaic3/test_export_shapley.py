import unittest
import numpy as np
if __package__:
    from .export_shapley import attribution,coalitions
    from .test_export import fixture
    from .export import pack,unpack,compile_graph,predict
else:
    from export_shapley import attribution,coalitions
    from test_export import fixture
    from export import pack,unpack,compile_graph,predict


class CoalitionChecks(unittest.TestCase):
    def test_interactions(self):
        self.assertEqual(attribution([0,1,4,7]),[2.,5.])
        self.assertEqual(attribution([0]*255+[1]),[.125]*8)
        with self.assertRaises(ValueError):
            attribution([0,1,2])

    def test_masking(self):
        d=unpack(pack([fixture(w=16,l=2,m=4)]))[0]
        x=np.random.default_rng(77).normal(size=(15,16))
        y=np.arange(15)%5
        layers,h,b=compile_graph(d)
        class Static:
            def __init__(self):
                self.weights=d["bank"][d["defs"][d["indices"]]]
            def __call__(self):
                layers2=[(step,src,a,self.weights[l,:,1]/np.sqrt(np.float32(2)))
                         for l,(step,src,a,_) in enumerate(layers)]
                return predict((layers2,h,b),x)
        r=coalitions(Static(),d["indices"],4,y)
        for mask in range(16):
            # Deleting the two input rows also zeros both output contributions.
            graph=compile_graph(d)
            for j,(_,_,stage,_) in enumerate(graph[0]):
                stage[((mask>>d["indices"][j])&1)==0]=0
            self.assertEqual((predict(graph,x).argmax(1)==y).sum(),r["correct"][mask])


if __name__=="__main__":
    unittest.main()
