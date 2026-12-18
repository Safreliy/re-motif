"""Inspect backing storage rather than counting aliases or narrow views twice."""
import torch


def cache_bytes(cache,cpu_detail=None):
    visited = set()
    storage = set()
    tally = {}

    def visit(obj,path):
        if obj is None or id(obj) in visited:
            return
        visited.add(id(obj))
        if torch.is_tensor(obj):
            data = obj.untyped_storage()
            ident = (obj.device, data.data_ptr())
            if ident not in storage:
                key = str(obj.device)
                tally[key] = tally.get(key,0)+data.nbytes()
                storage.add(ident)
                if obj.device.type=='cpu' and cpu_detail is not None:
                    cpu_detail.append(dict(path=path,shape=list(obj.shape),dtype=str(obj.dtype),
                                           nbytes=data.nbytes()))
        elif isinstance(obj, (tuple,list,dict)):
            for k,el in (obj.items() if isinstance(obj,dict) else enumerate(obj)):
                visit(el,f"{path}.{k}")
        elif hasattr(obj,'__dict__') and not callable(obj):
            visit(vars(obj),path)
    visit(cache,"cache")
    return tally
