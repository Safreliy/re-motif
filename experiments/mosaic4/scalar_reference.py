"""Nested Python scalar interpreter with an independent reverse-mode tape.

No tensor operations, batched compiler, flattening, or autograd. Inputs, rows,
and outputs are ordinary lists of floats. Intended for small numerical checks.
"""
from math import exp, tanh


def _activation(z, kind):
    if kind == 'relu':
        return max(0., z), float(z > 0)
    if kind == 'id':
        return z, 1.
    if kind == 'tanh':
        t = tanh(z)
        return t, 1-t*t
    if kind == 'silu':
        a = exp(-abs(z))
        s = (1 if z >= 0 else a)/(1+a)
        return z*s, s*(1+z*(1-s))
    raise ValueError(kind)


def run(lib, graph, weights, x, cotangent=None):
    values = list(x)
    tape = []

    def evaluate(g, refs):
        if 'nodes' not in g:
            outs = []
            for row, kind in zip(g['addr'], g['act']):
                coefs = weights[row]
                z = coefs[-1]
                for i, r in enumerate(refs):
                    z += coefs[i]*values[r]
                v, derivative = _activation(z, kind)
                outs.append(len(values))
                tape.append((len(values), row, refs, derivative))
                values.append(v)
            return outs
        local = refs.copy()
        for k, sources in g['nodes']:
            # Repeated references retain one value and one adjoint.
            local.extend(evaluate(lib[k], [local[i] for i in sources]))
        return [local[i] for i in g['out']]

    indices = evaluate(graph, list(range(len(x))))
    result = [values[i] for i in indices]
    if cotangent is None:
        return result
    if len(cotangent) != len(indices):
        raise ValueError('cotangent shape')
    adj = [0.]*len(values)
    dw = [[0.]*len(row) for row in weights]
    for i, d in zip(indices, cotangent):
        adj[i] += d
    for dst, row, refs, derivative in reversed(tape):
        delta = adj[dst]*derivative
        dw[row][-1] += delta
        for i, r in enumerate(refs):
            dw[row][i] += delta*values[r]
            adj[r] += delta*weights[row][i]
    return result, adj[:len(x)], dw

