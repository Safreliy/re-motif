import unittest
import torch
from .sql_adapt import train,route,cache


class Adapt(unittest.TestCase):
    def test_train_calibration_only(self):
        torch.manual_seed(8)
        bank = dict(gate=torch.randn(3,8,64)*.1,up=torch.randn(3,8,64)*.1,
                    down=torch.randn(3,64,8)*.1,gain=torch.rand(3,8),
                    ids=torch.tensor([[0,1],[2,0],[2,1]]),coef=torch.ones(3,2))
        data = {}
        for s in ('train','calibration'):
            d = dict(x=torch.randn(8,64),r=torch.randint(3,(8,2)),p=torch.rand(8,2),
                     residual=torch.randn(8,128),shared=torch.rand(8,64),weight=torch.ones(8,2),
                     labels=torch.arange(8)%4)
            d['y'],d['mid'] = cache(bank,d['x'],d['r'])
            data[s]=d
        mixer = torch.nn.Linear(128,64).requires_grad_(False)
        head = torch.randn(4,64)
        for mode in ('static','dynamic','lora'):
            model,result = train(bank,data,mixer,head,mode)
            self.assertEqual(result['selected_calibration'],min(v['calibration'] for v in result['history']))
            self.assertEqual(route(model,data['train']).shape,(8,64))
            self.assertLess(result['history'][-1]['train'],result['history'][0]['train'])
