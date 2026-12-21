"""Sequential CPU state rotation, shared exact prefixes, one device layer at a time."""
from collections import Counter
import json
import time

import torch


def run_layers(t, documents, configs, make_bank, checkpoint=print):
    now = time.perf_counter
    cuda = torch.device(t.device).type=='cuda'

    def sync():
        if cuda:
            torch.cuda.synchronize(t.device)

    start = now()
    initial = [t.embed(ids).cpu() for ids in documents]
    per_model = sum(h.nbytes for h in initial)
    plans = {'teacher':{},**configs}
    states = {name:initial for name in plans}
    print(json.dumps(dict(embedding_s=now()-start,bytes_per_model=per_model)),flush=True)
    for i in range(t.config.num_hidden_layers):
        start = now()
        layer = t.layer(i)
        sync()
        loaded = now()
        source = layer.mlp.experts
        # Each distinct pair (input history, current replacement) runs once.
        # Keep the lists themselves alive until the end of a layer to avoid id reuse.
        keys = {name:(id(states[name]),json.dumps(p.get(i),sort_keys=True))
                for name,p in plans.items()}
        consumers = Counter(key[0] for key in set(keys.values()))
        cache = {}
        timings = {}
        for name,key in keys.items():
            if key in cache:
                continue
            before = now()
            change = plans[name].get(i)
            if change is not None:
                layer.mlp.experts = make_bank(change,i,source)
                sync()
            ready = now()
            batch = states[name]
            consumers[key[0]] -= 1
            outputs = []
            for j,ids in enumerate(documents):
                outputs.append(t.step(layer,batch[j].to(t.device),ids).cpu())
                if not consumers[key[0]]:
                    batch[j] = None
            cache[key] = outputs
            layer.mlp.experts = source
            timings[name] = [ready-before,now()-ready]
        states = {name:cache[key] for name,key in keys.items()}
        del layer,source
        print(json.dumps(dict(index=i,load_s=loaded-start,branches=timings)),flush=True)
        checkpoint(i)
    return states
