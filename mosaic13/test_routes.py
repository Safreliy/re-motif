"""Test the effect of permuting summed ports inside a single-stage FFN."""
import itertools
import unittest
import torch

if __package__:
    from .model import Model,Config
    from .route_audit import describe
else:
    from model import Model,Config
    from route_audit import describe


def permute(rows):
    """All p! port permutations per layer, keeping the other rows fixed."""
    for layer,row in enumerate(rows):
        for alternate in itertools.permutations(row):
            yield rows[:layer]+[list(alternate)]+rows[layer+1:]


def max_error(routes):
    torch.manual_seed(17)
    model = Model(Config(kind="shared",d=16,seq=5,vocab=32,hidden=24)).double()
    ids = torch.arange(10).reshape(2,5)
    def run(matrix):
        model.ffn.routes.copy_(torch.tensor(matrix))
        logits = model(ids)
        grads = torch.autograd.grad(logits.square().sum(), tuple(model.parameters()))
        return logits.detach(), torch.cat([g.flatten() for g in grads])
    logits, grads = run(routes)
    fwd, bwd = 0.,0.
    for matrix in permute(routes):
        y, dy = run(matrix)
        fwd = max(fwd,float((y-logits).abs().max()))
        bwd = max(bwd,float((dy-grads).abs().max()))
    return fwd,bwd


class PermutationTests(unittest.TestCase):
    def test_invariance(self):
        rows = Model(Config(kind="shared",d=16,seq=5,vocab=32,hidden=24)).graph()["routes"]
        fwd,bwd = max_error(rows)
        self.assertLess(fwd,1e-12)
        self.assertLess(bwd,1e-10)
        graph = describe(rows,8)
        self.assertEqual(graph["distinct"],6)
        self.assertEqual(graph["rank"],4)
        self.assertEqual(graph["identical_columns"],[[2,3],[6,7]])
        self.assertEqual(graph["intersections"],dict(zip("01234",[3,4,4,4,0])))

    def test_multiplicity(self):
        graph=describe([[0,1,1],[1,0,1],[0,0,1]],2)
        self.assertEqual(graph["distinct"],2)
        self.assertEqual(graph["overlap"][0],[3,3,2])
        self.assertEqual(graph["rank"],2)
        self.assertEqual(graph["duplicate_slots"],3)


if __name__=="__main__":
    unittest.main()
