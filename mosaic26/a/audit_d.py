"""Independent Olala L00 file and calibration audit. No D imports."""
import hashlib
import json
import math
from pathlib import Path
import sys
import torch


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def tensor_size(item):
    if torch.is_tensor(item):
        return item.numel()*item.element_size()
    if isinstance(item,dict):
        return sum(map(tensor_size,item.values()))
    if isinstance(item,(list,tuple)):
        return sum(map(tensor_size,item))
    return 0


def decode(matrix,books):
    h,w = matrix['shape']
    idx = matrix['indices']
    assert idx.dtype==torch.uint8 and matrix['scale'].dtype==torch.float16
    if 'bits' in matrix:
        bits = matrix['bits']
        assert bits in (4,5) and matrix['block']==32
        # Expand bytes in little-endian bit order, regroup to scalar codes.
        planes = idx.unsqueeze(2).bitwise_right_shift(torch.arange(8,dtype=torch.uint8))&1
        digits = planes.reshape(h,w,bits).float()
        values = digits @ (2.**torch.arange(bits)) - 2**(bits-1)
        scale = matrix['scale'].float().repeat_interleave(32,dim=1)
        key = matrix.get('residual_book')
    else:
        first,key = matrix['books']
        values = torch.index_select(books[first],0,idx.flatten().long()).float().view(h,w)
        scale = matrix['scale'].float().view(h,1)
    if key is not None:
        mask = matrix['residual_present']
        residual = matrix['residual']
        assert mask.dtype==torch.bool and residual.dtype==torch.uint8
        assert residual.shape[0]==int(mask.sum())
        add = torch.zeros_like(values)
        add[mask] = books[key][residual.long()].reshape(len(residual),w).float()
        values += add
    return (values*scale).bfloat16()


def original(folder,receipt):
    header = folder/'header.bin'
    assert sha(header)==receipt['header_sha256']
    info = json.loads(header.read_bytes()[8:])
    roles = {}
    for filename,digest in receipt['verified_ranges'].items():
        path = folder/filename
        assert sha(path)==digest
        begin,end = map(int,path.stem.split('-'))
        assert end-begin==path.stat().st_size
        for role,name in (('up','experts'),('down','output_experts')):
            spec = info[f'model.layers.0.mlp.experts.{name}.weight']
            lo,hi = [header.stat().st_size+offset for offset in spec['data_offsets']]
            if begin<=lo<hi<=end:
                assert spec['dtype']=='BF16'
                data = torch.from_file(str(path),size=(end-begin)//2,dtype=torch.bfloat16)
                roles[role] = data[(lo-begin)//2:(hi-begin)//2].view(spec['shape'])
    return roles


def audit(file,inputs,weights,ref):
    row = json.loads(file.with_suffix('.json').read_text())
    assert sha(file)==row['artifact_sha256']
    assert file.stat().st_size==row['artifact_bytes']
    obj = torch.load(file,weights_only=True,map_location='cpu')
    assert tensor_size(obj)==row['tensor_bytes']
    ids = obj['expert_ids']
    assert obj['mode']==row['mode'] and obj['layer']==row['layer']==0
    assert ids==row['expert_ids'] and len(set(ids))==row['size']
    assert set(obj['matrices'])=={f'{i}/{k}' for i in ids for k in ('up','down')}
    for k in ('header_sha256','verified_ranges','capture_sha256'):
        assert ref[k]==row[k]
    if row['cap_source_bytes']:
        cap = file.parent/f"L00-{len(ids)}-shared-{row['seed']}.pt"
        assert sha(cap)==row['cap_source_sha256']
        assert file.stat().st_size<=cap.stat().st_size==row['cap_source_bytes']
    books = obj.get('books',{})
    assert all(v.dtype==torch.float16 for v in books.values())
    x = inputs['x']
    pred,teacher = torch.zeros_like(x,dtype=torch.float64),torch.zeros_like(x,dtype=torch.float64)
    routes = torch.zeros(len(x),dtype=torch.long)
    used = dropped = 0
    err = energy = 0.
    for e in ids:
        index,slot = torch.where((inputs['ids']==e)&(inputs['route']!=0))
        y = x[index]
        native_y = ((y @ weights['up'][e].T).relu().square() @ weights['down'][e].T)
        assert torch.equal(native_y,inputs['expert_y'][index,slot]), e
        for role in ('up','down'):
            matrix = obj['matrices'][f'{e}/{role}']
            w = decode(matrix,books)
            if 'residual_present' in matrix:
                dropped += int((~matrix['residual_present']).sum())
            native = weights[role][e]
            assert native.shape==w.shape
            used += native.numel()*2
            err += (w.double()-native.double()).square().sum().item()
            energy += native.double().square().sum().item()
            y = y @ w.T
            if role=='up':
                y = y.clamp_min(0).square()
        gate = inputs['route'][index,slot,None].double()
        pred[index] += y.double()*gate
        teacher[index] += inputs['expert_y'][index,slot].double()*gate
        routes[index] += 1
    assert dropped==row.get('residual_rows_dropped',0)
    assert used==row['native_weight_bytes']
    assert row['modeled_model_file_bytes']==row['original_model_file_bytes']-used+file.stat().st_size
    assert [v['doc'] for v in row['documents']]==[9,10]
    for doc in row['documents']:
        mask = inputs['doc_id']==doc['doc']
        assert int(routes[mask].sum())==doc['routes']
        assert math.isclose((teacher[mask]-pred[mask]).square().sum().item(),doc['sse'],rel_tol=2e-5)
        assert math.isclose(teacher[mask].square().sum().item(),doc['energy'],rel_tol=2e-5)
    nmse = ((teacher-pred).square().sum()/teacher.square().sum()).item()
    assert math.isclose(nmse,row['cal_mix_nmse'],rel_tol=2e-5)
    return dict(name=file.name,sha=sha(file),receipt=sha(file.with_suffix('.json')),
                bytes=file.stat().st_size,tensors=tensor_size(obj),dropped=dropped,
                routes=int(routes.sum()),weight_nmse=err/energy,cal_mix_nmse=nmse,
                reported=row['cal_mix_nmse'],diff=nmse-row['cal_mix_nmse'])


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    folder,root,out = map(Path,sys.argv[1:])
    ref = json.loads((folder/'L00-4-shared-2501.json').read_text())
    capture = root/'p23/L00-train.pt'
    assert sha(capture)==ref['capture_sha256']
    src = torch.load(capture,weights_only=True,mmap=True)
    data = {k:src[k][src['doc_id']>=9] for k in ('x','ids','route','expert_y','doc_id')}
    native = original(root/'olala/ranges',ref)
    rows = []
    for path in sorted(folder.glob('L00-*.pt')):
        print(path.name,flush=True)
        rows.append(audit(path,data,native,ref))
        print(rows[-1]['cal_mix_nmse'],rows[-1]['diff'],flush=True)
    out.write_text(json.dumps(rows,indent=2)+'\n')
