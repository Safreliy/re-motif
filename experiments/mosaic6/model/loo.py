"""Support-only leave-one-out ridge criterion for discrete route edits."""
import torch
from torch.nn import functional as F


def design(features):
    # A constant coordinate gives a penalized intercept. No joint centering,
    # standardization, or other statistics involving the held-out query.
    return F.pad(F.normalize(features,dim=1),(0,1),value=1.)


def solve(x, penalty):
    a = x.T @ x
    a.diagonal().add_(penalty)
    return torch.linalg.solve_ex(a,x.T).result


@torch.no_grad()
def losses(features, labels, nclasses, penalty=.1):
    """Lower is better. The probe head and all optimizer states remain unchanged."""
    x = design(features)
    y = F.one_hot(labels,nclasses).to(x)
    inv_xt = solve(x,penalty)
    residual = y - x @ (inv_xt @ y)
    leverage = (x * inv_xt.T).sum(1,keepdim=True)
    return (residual/(1-leverage)).square().sum(1)


def score(features, labels, nclasses, penalty=.1):
    return losses(features,labels,nclasses,penalty).mean()


def robust(per_image, nclasses, z=1.):
    """Paired class-stability heuristic, not a confidence bound.

    Row zero is the unedited parent, columns are balanced and class-major,
    as produced by runner.trainer.subset.
    """
    if per_image.ndim!=2 or per_image.shape[1]%nclasses or nclasses<2 or z<0:
        raise ValueError('expected class-major, balanced support')
    delta = (per_image-per_image[:1]).reshape(len(per_image),nclasses,-1).mean(2)
    return per_image.mean(1) + z * delta.std(dim=1,unbiased=True) / nclasses**.5


def check(device):
    torch.manual_seed(1402)
    x = torch.randn(15,9,dtype=torch.float64,device=device)
    labels = torch.arange(len(x),device=device)%3
    y = F.one_hot(labels,3).to(x)
    design_x = design(x)
    # Refit each excluded observation from scratch using the dual formula.
    errors = []
    for i in range(len(x)):
        mask = torch.arange(len(x),device=device)!=i
        train = design_x[mask]
        k = train @ train.T + .1*torch.eye(len(train),device=device,dtype=x.dtype)
        pred = design_x[i] @ train.T @ torch.linalg.solve(k,y[mask])
        errors.append((pred-y[i]).square().sum())
    expected = torch.stack(errors).mean()
    actual = score(x,labels,3)
    torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
    pairs = torch.tensor([[1.,1.,1.,1.],[.9,.9,.9,.9],[.4,.4,1.3,1.3]],
                         device=device,dtype=x.dtype)
    assert robust(pairs,2,0.).argmin().item()==2
    assert robust(pairs,2,1.).argmin().item()==1
    assert robust(pairs[[0,2]],2,1.).argmin().item()==0
    print(device,'ridge LOO',float(actual),'abs error',float((actual-expected).abs()))


if __name__=='__main__':
    check('cpu')
    if torch.cuda.is_available():
        check('cuda')
