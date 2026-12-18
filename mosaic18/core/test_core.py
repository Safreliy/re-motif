"""Run with PYTHONPATH=mosaic18 python -m unittest mosaic18.core.test_core."""
import unittest
import torch
from train import batch_at, build_model


class Controls(unittest.TestCase):
    def test_architectures(self):
        for variant in ['narrow','bank:matrix','bank:matrix_gate']:
            with torch.device('meta'):
                model = build_model(variant)
            extra = 12288 if variant.endswith('gate') else 0
            self.assertEqual(sum(p.numel() for p in model.parameters()),73425920+extra)
            self.assertEqual(sum(p.numel() for p in model.ffn.parameters()),18874368+extra)

    def test_pairs(self):
        def base(variant):
            return {k:v for k,v in build_model(variant,d=32,heads=4,hidden=96,context=16).named_parameters()
                    if not k.startswith('ffn.')}
        ref = base('narrow')
        for variant in ['bank:matrix','bank:matrix_gate']:
            torch.testing.assert_close(base(variant),ref,rtol=0,atol=0)

    def test_stream(self):
        data = torch.arange(41,dtype=torch.int32)
        for step in range(1,101):
            x,y=batch_at(data,step,3,4)
            expected=torch.arange((step-1)*12,step*12+1)%41
            self.assertTrue(torch.equal(x.flatten(),expected[:-1]))
            self.assertTrue(torch.equal(y.flatten(),expected[1:]))

    def test_early_training_replay(self):
        from core.v1 import train as early
        from optim_a import make_optimizer, set_lr
        import train
        data = torch.arange(81,dtype=torch.int32)
        for variant in ['narrow','bank:matrix','bank:matrix_gate']:
            kwargs = dict(variant=variant,seed=180701,d=16,heads=2,hidden=96,context=8)
            old, new = early.build_model(**kwargs), train.build_model(**kwargs)
            old_opt = torch.optim.AdamW(old.parameters(),lr=.0005,betas=(.9,.95),weight_decay=.1,fused=False)
            new_opt = make_optimizer(new,.0005,False)
            for step in range(1,8):
                lr = .0005/step
                old_opt.param_groups[0]['lr'] = lr
                set_lr(new_opt,lr)
                for module,model,opt in [(early,old,old_opt),(train,new,new_opt)]:
                    x,y = module.batch_at(data,step,2,8)
                    opt.zero_grad(set_to_none=True)
                    module.loss(model,x,y.long(),False).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
                torch.testing.assert_close(old.state_dict(),new.state_dict(),rtol=0,atol=0)

    def test_checkpoint_reserve(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from train import save_weights
        model = torch.nn.Linear(2,3,bias=False)
        model.register_buffer('index',torch.arange(4))
        payload = 6*4 + 4*8
        limit = (10<<30) + payload + (64<<20)
        with TemporaryDirectory() as root, patch('train.shutil.disk_usage') as usage:
            path = Path(root)/'weights.pt'
            for free in (0,limit-1,limit):
                usage.return_value.free = free
                with self.assertRaisesRegex(OSError,'DISK_RESERVE'):
                    save_weights(model,path)
                self.assertFalse(path.exists())
            usage.return_value.free = limit+1
            stats = save_weights(model,path)
            usage.assert_called_with(path.parent)
            self.assertEqual(stats['payload'],payload)
            torch.testing.assert_close(torch.load(path,weights_only=True),model.state_dict())
            with self.assertRaises(FileExistsError):
                save_weights(model,path)
