"""Cross-check D02 isolation with the pinned cache and synthetic 40-layer states."""
import ast
import __future__
from collections import Counter
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

from cache_boundary import classes
from check_s import require, sha
from mosaic22.c_spec.crop_isolation import capture, compare, compare_fingerprints, fingerprints


def verify(cache_file, model_file):
    _,linear,compressed = classes(cache_file)
    raw = model_file.read_bytes()
    require(sha(raw)=='6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce','model')
    tree = ast.parse(raw)
    tree.body = [node for node in tree.body if isinstance(node,ast.FunctionDef)
                 and node.name=='prepare_compression_groups']
    namespace = dict(torch=torch,F=torch.nn.functional)
    exec(compile(tree,str(model_file),'exec',flags=__future__.annotations.compiler_flag),namespace)
    prepare = namespace['prepare_compression_groups']
    qsa = {i:4 for i in range(3,40,4)}
    expected_counts = dict(layer_length=40,linear_length=30,recurrent=30,conv=30,ple_conv=1,
                           ple_tokens=1,keys=10,values=10,qsa_complete_pools=10,
                           qsa_masked_pools=10,qsa_raw_tail=10)

    def fresh():
        layers = [compressed() if i in qsa else linear(number_of_states=3 if i==1 else 1)
                  for i in range(40)]
        return SimpleNamespace(layers=layers,get_seq_length=layers[3].get_seq_length)

    def advance(cache,start,end,offset=0):
        ids = torch.arange(start,end,dtype=torch.float32)
        if offset:
            ids[-2:] += offset
        for i,layer in enumerate(cache.layers):
            x = ids + i*1000
            if i in qsa:
                block = x[None,:,None]
                layer.update(block[:,None],-block[:,None])
                mask = torch.arange(end+1)[None]
                groups,tail = prepare(block,mask,4,layer.compression_tails.get('indexer'))
                layer.update_compressed_states(groups.mean(2),mask,end-start,4,tail=tail,groups=groups)
            else:
                layer.update_conv_state(x[None,None],0,conv_kernel_size=4)
                layer.update_recurrent_state(list(x.unbind()))
                if i==1:
                    layer.update_conv_state(x[None,None],1,conv_kernel_size=9)
                    layer.update_conv_state(x.long()[None],2,conv_kernel_size=2)

    prefix = 256
    for kept in (1,2):
        baseline = fresh()
        advance(baseline,0,prefix)
        for pos in range(prefix,prefix+kept):
            advance(baseline,pos,pos+1)
        snapshots = [capture(baseline,qsa,prefix,kept)]
        for step in (1,2,3):
            advance(baseline,prefix+kept+step-1,prefix+kept+step)
            snapshots.append(capture(baseline,qsa,prefix,kept+step))
        suffix_a = []
        for offset in (1,257):
            state = fresh()
            advance(state,0,prefix)
            for layer in state.layers:
                layer.activate_past_recording(recurrent_states_to_keep=kept+1)
            advance(state,prefix,prefix+kept+2,offset)
            retained = capture(state,qsa,prefix,kept,2)
            require(Counter(k[0] for k in retained)==expected_counts,'field census')
            for layer in state.layers:
                layer.crop(-2)
            for step in range(4):
                if step:
                    for layer in state.layers:
                        layer.activate_past_recording(recurrent_states_to_keep=0)
                    advance(state,prefix+kept+step-1,prefix+kept+step)
                    for layer in state.layers:
                        layer.crop(0)
                actual = capture(state,qsa,prefix,kept+step)
                require(compare(snapshots[step],actual)['visible_exact'],'clean continuation')
                if not step:
                    require(compare(retained,actual)['visible_exact'],'crop')
                if offset==1:
                    suffix_a.append(fingerprints(actual))
                else:
                    require(compare_fingerprints(suffix_a[step],actual)['visible_exact'],'suffix influence')
            # Invalidating a real PLE entry must block the gate.
            actual['ple_tokens',1,2][0,-1] += 1
            require(not compare(snapshots[-1],actual)['visible_exact'],'PLE sensitivity')
    print('4 crops, 16 continuation states and 4 PLE negative controls checked',sum(expected_counts.values()))


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
