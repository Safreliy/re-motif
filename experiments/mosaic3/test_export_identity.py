"""The vectorized cross-bank statistics must agree with explicit pair enumeration."""
import unittest
import numpy as np
if __package__:
    from .export_identity import score
else:
    from export_identity import score


class IdentityChecks(unittest.TestCase):
    def test_examples(self):
        grid=np.broadcast_to(np.arange(4)[None,:,None,None,None],(3,4,5,2,8))
        task=score(grid)
        tied=score(grid*0)
        for k in ("hamming","histogram"):
            self.assertEqual(task[k]["accuracy"],100)
            self.assertEqual(tied[k]["accuracy"],25)
        self.assertEqual(task["gap_pp"]["actual"],100)
        self.assertEqual(task["gap_pp"]["permutations"],576)
        self.assertEqual(tied["gap_pp"]["actual"],0)

    def test_brute(self):
        grid=np.random.default_rng(19).integers(4,size=(3,4,3,3,8))
        x=score(grid)
        scores=[[],[]]
        gaps=[]
        for rep,task,bank in np.ndindex(grid.shape[:3]):
            item=grid[rep,task,bank]
            def frequencies(row):
                return np.array([np.bincount(line,minlength=4) for line in row])
            distances=[]
            for candidate in range(4):
                group=[grid[r,candidate,b] for r in range(3) for b in range(3)
                       if r!=rep and b!=bank]
                center=np.mean([frequencies(other) for other in group],axis=0)
                distances.append([np.mean([item!=other for other in group]),
                                  np.linalg.norm(frequencies(item)-center)])
            h,c=np.transpose(distances)
            gaps.append(np.delete(h,task).mean()-h[task])
            for arr,s in zip((h,c),scores):
                s.append((arr[task]==arr.min())/int((arr==arr.min()).sum()))
        for k,s in zip(("hamming","histogram"),scores):
            self.assertAlmostEqual(x[k]["accuracy"],100*np.mean(s))
        self.assertAlmostEqual(x["gap_pp"]["actual"],100*np.mean(gaps))


if __name__=="__main__":
    unittest.main()
