import torch
from mosaic26.a.policy import Specialize


def main():
    torch.set_num_threads(2)
    torch.manual_seed(26)
    module = Specialize()
    recipe = torch.nn.Parameter(torch.ones(4,12))
    target = torch.randn_like(recipe)
    opt = torch.optim.AdamW([recipe,*module.parameters()], lr=.01)
    for step in range(1,25):
        opt.zero_grad()
        (module(recipe)-target).square().mean().backward()
        opt.step()
        before = module(recipe).detach()
        for row in module.update(recipe,opt,step,24):
            print(step,row["added"])
        assert torch.equal(before,module(recipe))
    copy = Specialize()
    copy.load_state_dict(module.state_dict())
    assert torch.equal(copy(recipe),before)
    assert module.mask.sum()==12 and (before-recipe).abs().max()>0
    module.merge(recipe,opt,module.mask.clone())
    assert torch.equal(before,module(recipe)) and not module.mask.any()
    assert opt.state[module.delta]["exp_avg"].count_nonzero()==0
    print("roundtrip, split and merge OK")


if __name__ == "__main__":
    main()
