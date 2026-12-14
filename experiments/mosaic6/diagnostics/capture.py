"""Small fixed trace samples for the independent browser implementation."""
from base64 import b64encode
import hashlib
import numpy as np
import torch

from .codec import encode, memory, restore
from .probe import frozen


def selected(logits, labels):
    """V's trace convention: first two distinct labels in each outcome group."""
    ok = np.argmax(logits,axis=1)==labels
    for target in (True, False):
        seen = set()
        for i in np.flatnonzero(ok==target):
            if labels[i] not in seen:
                yield int(i)
                seen.add(labels[i])
                if len(seen)==2:
                    break


def occurrence(m, task):
    """Prefer inherited new types, then new types, then source. Ties by slot."""
    routes = m.tasks[task]['map']

    def priority(i):
        t = routes[i]
        born = m.defs[t]['born']
        return (born=='source', born==task, i)

    index = min(range(len(routes)), key=priority)
    q = routes[index]
    p = m.defs[q]['left']
    return dict(root=q, nested=p, index=index, kernel=m.defs[p]['left'])


@torch.inference_mode(False)
def capture(m, x, y, ids, task, result, archive):
    from model import restore as model_restore
    indices = list(selected(np.array(result['logits']), np.array(result['labels'])))
    with frozen(m):
        blob = encode(m.export())
        decoded = restore(blob, model_restore).to(x.device)
        if encode(decoded.export()) != blob:
            raise ValueError('archive roundtrip failed')
        focus = occurrence(decoded, task)
        inputs = x.detach()[indices].clone()
        rgb = (inputs*127.5+127.5).round().clamp(0,255).byte()
        if ((rgb.float()-127.5)/127.5-inputs).abs().max().item() > 1e-6:
            raise ValueError('expected normalized RGB')
        with torch.no_grad():
            z = decoded(inputs, task)
            ref = m(inputs, task)
            torch.testing.assert_close(z, ref, rtol=0, atol=0)
            variants = {}
            for key in ('root','nested'):
                decoded.intervene = {focus[key]: 'identity'}
                variants[key] = decoded(inputs, task).tolist()
            decoded.intervene = {}
        # Verify the derivative w.r.t. the one shared kernel tensor, all uses.
        decoded.bank.requires_grad_(True)
        samples = []
        with torch.enable_grad():
            for row,i in enumerate(indices):
                image = inputs[row:row+1].clone().requires_grad_(True)
                cls = int(z[row].argmax())
                single = decoded(image,task)[0]
                g, dx = torch.autograd.grad(single[cls], (decoded.bank,image))
                grad = g[focus['kernel']].flatten()
                w = int(grad.abs().argmax())
                pixel = int(dx.flatten().abs().argmax())
                raw = rgb[row].cpu().numpy().tobytes()
                samples.append(dict(index=i, id=int(ids[i]), truth=int(y[i]),
                                    rgb=b64encode(raw).decode('ascii'),
                                    rgb_sha256=hashlib.sha256(raw).hexdigest(),
                                    logits=z[row].tolist(), variants={k:v[row] for k,v in variants.items()},
                                    cls=cls, weight_index=w, slope=float(grad[w]),
                                    pixel=pixel, rgb_slope=float(dx.flatten()[pixel])))
        tmp = archive.with_suffix('.mv6.tmp')
        tmp.write_bytes(blob)
        tmp.replace(archive)
        return dict(focus=focus, samples=samples, memory=memory(blob), archive=archive.name,
                    sha256=hashlib.sha256(blob).hexdigest())


def test_codec(model, x, task):
    from model import restore as model_restore
    with frozen(model), torch.no_grad():
        blob = encode(model.export())
        copy = restore(blob, model_restore).to(x.device)
        torch.testing.assert_close(copy(x,task),model(x,task),rtol=0,atol=0)
        return memory(blob)
