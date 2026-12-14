"""Check visible node equations, address highlights and readout in offline Chromium."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

from playwright.sync_api import sync_playwright
import torch

import codec
import data
from model import DILATIONS

# Exercise the existing click handler of the route grid at cell (o,g).
READ = """([l,o,g])=>{
 const $=x=>document.getElementById(x);
 const canvas=$('routeMap').querySelectorAll('canvas')[l];
 canvas.onclick({offsetX:(o+.5)*canvas.clientWidth/64, offsetY:(g+.5)*canvas.clientHeight/4});
 const {route,cls,focus,run}=reader.state;
 const colors=()=>Array.from($('routeMap').querySelectorAll('canvas'),c=>{
    const ctx=c.getContext('2d'), pixels=ctx.getImageData(0,0,c.width,c.height).data;
    return Array.from({length:256},(_,i)=>{
      const s=4*((16*(i%4)+7)*c.width+16*(i>>2)+7);
      return pixels[s]*65536+pixels[s+1]*256+pixels[s+2]
    })
 });
 const text=id=>$(id).innerText;
 const a={route,cls,focus,logits:Array.from(run.logits),pixel:text('pixel'),
   weight:text('weightMath'), slope:$('weightMath').dataset.slope, label:text('routeLabel'),
   className:tracePayload.tasks[$('case').value].labels[cls], edge:text('routeMath'),node:text('nodeMath'),meta:text('traceMeta'),
   pool:text('pooling'), sums:Array.from($('pooling').querySelectorAll('span'),e=>e.innerText),
   labels:Array.from($('lineage').querySelectorAll('button'),b=>b.innerText),
   tiles:Array.from(document.querySelectorAll('#film .poolTile span'),s=>s.title),
   selected: Array.from($('stencil').children).findIndex(b=>b.classList.contains('pick')),
   coeff:Array.from($('stencil').children,b=>b.title),counts:text('reuseCounts'),colors:colors()};
 a.markers=Array.from($('film').querySelectorAll('canvas'), c=>{
   const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
   const w=c.width/30;
   return Array.from({length:w*w},(_,i)=>{
     const s=4*((30*Math.floor(i/w)+6)*c.width+30*(i%w)+6);
     return pixels[s]===35&&pixels[s+1]===50&&pixels[s+2]===83
   })
 });
 const children=Array.from($('lineage').querySelectorAll('button')).slice(1);
 const child=children.find(b=>Number(b.dataset.type)>=16)||children[0];
 if(child){child.click(); a.childCount=text('reuseCounts');a.childColors=colors()}
 return a;
}"""


def ports(defs):
    labels, tree = [], []
    for t, outs in enumerate([ [[]] for _ in range(16) ] + defs):
        for port, branches in enumerate(outs):
            labels.append((t, port))
            tree.append([len(tree)] + [i for child, _, _ in branches for i in tree[child]])
    return labels, tree


def check_display(r, expected):
    numbers = re.findall(r'[+−-]?\d+,\d{4}', r)
    parsed = [float(v.replace(',', '.').replace('−', '-')) for v in numbers]
    assert len(parsed) == len(expected), (r, parsed, expected)
    error = max(abs(a - float(b)) for a, b in zip(parsed, expected))
    assert error <= 0.000050001, (r, parsed, expected)
    return error


def check_colors(colors, text, target, ids, labels, tree):
    direct = nested = levels = 0
    for grid, layer in zip(colors, ids):
        active = False
        for color, slot in zip(grid, layer.flatten().tolist(), strict=True):
            same = labels[slot][0] == target
            n = sum(labels[i][0] == target for i in tree[slot][1:])
            assert color == (0x008574 if same else 0x965eb4 if n else 0xdae2df)
            direct += same
            nested += n
            active |= bool(same or n)
        levels += active
    assert list(map(int, re.findall(r'\d+', text))) == [target, direct, nested, levels, 6]
    return [direct, nested]


def check_mix(a, model, l, o, j, y, col, k, coeff, value, incoming, kernel, d_mix, d_z):
    """All positions from autograd, one term from the adjoint at the BN input."""
    full = float(d_mix[l, o, j])
    chosen = float(d_z[l][0, o, y, col] * (coeff / model.bank.mix.detach()[l,o,j]) * value)
    # Count valid nonzero uses and sum them independently of JS.
    side = incoming.shape[-1]
    d = DILATIONS[l]
    cols = torch.nn.functional.unfold(incoming[j][None,None], 3, dilation=d, padding=d)[0]
    if not model.spatial and l < 2:
        x = torch.arange(side).repeat(side)
        row = torch.arange(side).repeat_interleave(side)
        for tap in range(9):
            valid = ((x + tap%3 - 1)//2 == x//2) & ((row + tap//3 - 1)//2 == row//2)
            cols[tap,~valid] = 0
    all_terms = cols * (kernel / model.bank.mix.detach()[l,o,j])[:,None] * d_z[l][0,o].flatten()
    uses = int(torch.count_nonzero(all_terms))
    assert uses > 1 and abs(float(all_terms.sum()) - full) < 1e-11
    assert abs(float(all_terms[k, y*side + col]) - chosen) < 1e-12
    error = abs(float(a['slope']) - full)
    assert error < 1e-11
    assert a['label'] == f"L{l+1} · шаг {d} · {a['labels'][0]}"
    assert a['weight'].startswith(f"Влияние веса канала на логит «{a['className']}»")
    values = re.search(r'∂логит / ∂вес = (\S+) по .*?ребра (\S+)\. .*?равна (\S+)\. ', a['weight'], re.S)
    assert values, a['weight']
    for display, ref in zip(values.groups(), (full, chosen, full*.001)):
        normalized = display.replace('−','-').replace(',','.')
        assert float(normalized) == float(format(ref,'.5g')), (display, ref)
    return dict(full=full, edge=chosen, nonzero_terms=uses, js_error=error,
                rounded=list(values.groups()))


def verify(page, model, rgb, meta, image_id):
    x = (torch.tensor(rgb, dtype=torch.float64).unsqueeze(0) / 127.5 - 1).requires_grad_()
    model = model.double().eval().requires_grad_(False)
    model.bank.mix.requires_grad_(True)
    z = []
    hooks = [bn.register_forward_pre_hook(lambda module, args: z.append(args[0]))
             for bn in model.bank.norm]
    logits, acts = model(x, trace=True)
    for hook in hooks:
        hook.remove()
    cls = int(logits.argmax())
    dx, d_mix, *d_z = torch.autograd.grad(logits[0, cls], [x, model.bank.mix, *z], retain_graph=True)
    model.bank.mix.requires_grad_(False)
    logits = logits.detach()
    chain = [acts["patch"]] + [acts[f"level{i}"] for i in range(6)]
    acts = {k:v.detach() for k,v in acts.items()}
    x = x.detach()
    head = model.head.weight[cls].view(64, 4)
    bias = model.head.bias[cls]
    pooled = acts['readout'].view(64, 4)
    sums = (head * pooled).sum(0)
    ids = torch.tensor(model.hard_map()['ids'])
    labels, tree = ports(model.defs)
    weights = model.kernels()
    for l in (0, 2, 5):
        # First used port of greatest actual nesting depth at this level.
        def depth(i):
            return sum(labels[j][0] >= 16 for j in tree[i])
        idx = max(range(256), key=lambda i: depth(int(ids[l].flatten()[i])))
        o, g = divmod(idx, 4)
        slot = int(ids[l, o, g])
        t = labels[slot][0]
        a = page.evaluate(READ, [l, o, g])
        assert a['focus'] == l and a['cls'] == cls
        assert meta['task'] in a['meta'] and meta['bank'] in a['meta'] and '№ '+str(image_id)+' ' in a['meta'], (meta['raw'],meta['task'],meta['bank'],image_id,a['meta'])
        assert a['labels'] == [f'T{labels[i][0]}·{labels[i][1]}' for i in tree[slot]]
        direct = check_colors(a['colors'], a['counts'], t, ids, labels, tree)
        child = None
        if len(tree[slot]) > 1:
            ancestral = [labels[i][0] for i in tree[slot][1:]]
            child = check_colors(a['childColors'], a['childCount'], max(ancestral, key=lambda t: t >= 16), ids, labels, tree)
        delta = float((logits[0] - torch.tensor(a['logits'], dtype=torch.double)).abs().max())
        assert delta < 1e-10
        path, edge = a['route']['path'], a['route']['edge'][l]
        assert edge['id'] == slot and path[l+1]['o'] == o
        j, k = edge['j'], edge['k']
        assert j // 16 == g and j == path[l]['o'] and a['selected'] == k
        side = 16 if l < 2 else 8
        y, col = divmod(path[l+1]['p'], side)
        incoming = acts['patch' if not l else 'pool' if l == 2 else f'level{l-1}'][0]
        w = model.bank.mix[l, o, j]
        bn = model.bank.norm[l]
        kernel = weights[l][o,j].flatten()
        if kernel.numel() == 1:
            kernel = torch.nn.functional.pad(kernel, (4,4))
        for u, title in enumerate(a['coeff']):
            yy = y + DILATIONS[l] * (u//3-1)
            xx = col + DILATIONS[l] * (u%3-1)
            inside = 0 <= yy < side and 0 <= xx < side
            if not model.spatial and l < 2:
                inside &= (yy//2, xx//2) == (y//2, col//2)
            if not inside:
                assert title == 'За границей' and u != k
                continue
            assert title.startswith(f'({yy}, {xx}) ')
            assert abs(float(title.split()[-1]) - kernel[u]/w) < 5.01e-9
            if u == k:
                sy, sx = yy, xx
        value = incoming[j,sy,sx]
        assert a['edge'].startswith(f'к{j} ({sy}, {sx}) → к{o} ({y}, {col})')
        coeff = kernel[k]
        after = coeff * value * bn.weight[o] / (bn.running_var[o]+bn.eps).sqrt()
        sensitivity = check_mix(a, model, l, o, j, y, col, k, coeff, value, incoming, kernel, d_mix, d_z)
        errors = [check_display(a['edge'], [value, coeff/w, w, coeff, value*coeff, after])]
        node = acts['level'+str(l)][0,o,y,col]
        gradients = torch.autograd.grad(chain[l+1][0,o,y,col], chain[:l+1], retain_graph=True)
        marked = 0
        for level, grad in enumerate(gradients):
            index = path[level]
            bits = (grad[0,index['o']].flatten() != 0).tolist()
            markers = a['markers'][level]
            # The selected location's ring covers the ancestor mark.
            assert len(bits) == len(markers)
            for pos, (on, shown) in enumerate(zip(bits,markers)):
                if pos != index['p']:
                    assert on == shown, (image_id, l, level, pos, on, shown)
                    marked += on
        residual = incoming[o,y,col]
        activation = [float(v.replace('−','-').replace(',','.')) for v in re.findall('[+−-]?\\d+,\\d{4}', a['node'])]
        assert abs(activation[0] - residual) < 5.01e-5 and abs(activation[2] - node) < 5.01e-5
        assert abs(torch.nn.functional.silu(torch.tensor(sum(activation[:2]))) - node) < .00012
        if l == 2:
            v = acts['level1'][0,j,2*sy:2*sy+2,2*sx:2*sx+2].flatten()
            errors.append(check_display(a['node'].split('Среднее из ')[1], [*v,value]))
        px = a['route']['px']
        c, p = divmod(px, 1024)
        py, pc = divmod(p, 32)
        assert path[0]['p'] == 16*(py//2)+pc//2
        assert a['pixel'].startswith(f'({py}, {pc}) · {"RGB"[c]} = {int(rgb[c,py,pc])}')
        patch_w = model.bank.patch[0].weight[path[0]['o'],c,py%2,pc%2]
        errors.append(check_display(a['pixel'], [x.flatten()[px], patch_w, dx.flatten()[px]]))
        errors.append(check_display(a['pool'], [*sums, bias, logits[0,cls]]))
        last = path[-1]['o']
        for q, title in enumerate(a['tiles']):
            errors.append(check_display(title, [pooled[last,q], head[last,q]]))
        yield dict(raw=meta['raw'], image=image_id, level=l+1, slot=slot, lineage=a['labels'],
                   edge=a['edge'].splitlines()[0], selected=k, mix=sensitivity, direct_nested=direct, visible_ancestors=marked,
                   child_direct_nested=child, cls=cls, logit=float(logits[0,cls]),
                   quadrant_sums=sums.tolist(), bias=float(bias), display_error=max(errors),
                   logit_error=delta)


def audit(html, path, datasets, chromium):
    rows, network, errors = [], [], []
    with sync_playwright() as driver, zipfile.ZipFile(path) as z:
        browser = driver.chromium.launch(executable_path=chromium)
        page = browser.new_page(offline=True, viewport=dict(width=1440,height=950))
        page.set_default_timeout(150000)
        page.on("request",lambda req: network.append(req.url) if req.url.startswith(('https:', 'http:')) else None)
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.goto(html.resolve().as_uri())
        page.evaluate("document.querySelectorAll('details').forEach(d=>d.open=true)")
        index = {item['raw']:item for item in json.loads(z.read('index.json'))}
        for task in ('c12','c10all'):
            page.select_option('#case',task)
            for method in ('frequency','local_frequency','local_static'):
                page.select_option('#method',method)
                item = index[f'{method}_{task}_100_0_0.json']
                model = codec.decode(*[z.read(item[k]+'.'+k) for k in ('bank','task')])
                image_id = int(page.locator('#samples button.active').inner_text().split('№ ')[-1])
                rgb = datasets['c10' if task=='c10all' else 'c100'][image_id]
                rows.extend(verify(page, model, rgb, item, image_id))
        browser.close()
    assert not network and not errors, (network, errors)
    return dict(network=network, errors=errors, archive_sha=hashlib.sha256(path.read_bytes()).hexdigest(), rows=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('html','archive','c100','c10'):
        p.add_argument(field,type=Path)
    p.add_argument('--chromium',default='/usr/bin/chromium')
    args = p.parse_args()
    torch.set_num_threads(1)
    datasets = {k:data.read(getattr(args,k), k)[0]['test'] for k in ('c100','c10')}
    print(json.dumps(audit(args.html,args.archive,datasets,args.chromium), ensure_ascii=False, indent=2))
