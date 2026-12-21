"""CPU checks for selected, hash-bound installed cache classes with synthetic state.

This tests the crop primitive, not Qwen4's production of the snapshots it consumes.
"""
from abc import ABC, abstractmethod
import ast
from collections import defaultdict
import __future__
from pathlib import Path
import sys
import torch
from check_s import require,sha

CACHE = 'ecba41a19b244632e40e74569747deaa3128ea3ac16c1271dd07da6e0dfb6a2f'


def classes(path):
    raw = path.read_bytes()
    require(sha(raw)==CACHE,'cache source')
    # Only instantiate the audited layer classes. No other Transformers dependencies.
    tree = ast.parse(raw)
    names = {'DynamicCompressedLayer','CacheLayerMixin','DynamicLayer','LinearAttentionCacheLayerMixin','LinearAttentionLayer'}
    tree.body = [node for node in tree.body if isinstance(node,ast.ClassDef) and node.name in names]
    require(len(tree.body)==5,'layer definitions')
    data = dict(torch=torch, defaultdict=defaultdict, ABC=ABC, abstractmethod=abstractmethod, is_torchdynamo_compiling=lambda:False)
    exec(compile(tree,str(path),'exec'),data)
    return data['DynamicLayer'],data['LinearAttentionLayer'],data['DynamicCompressedLayer']


def run(path):
    dynamic,linear,_ = classes(path)
    cases = 0
    for k in (1,2,3,4,8):
        for accepted in range(k+1):
            kv, conv = dynamic(),linear(number_of_states=3)
            def update(start,end):
                tokens = torch.arange(start,end,dtype=torch.float32)
                kv.update(tokens[None,None,:,None], -tokens[None,None,:,None])
                for i,width in enumerate((4,9,2)):
                    values = (tokens+i*128)[None,None]
                    if i==2:
                        values = values[:,0].long()
                    conv.update_conv_state(values,i,conv_kernel_size=width)
                conv.update_recurrent_state(list(tokens.unbind()))
            update(0,12)
            conv.activate_past_recording(recurrent_states_to_keep=k)
            update(12,13+k)
            for layer in (kv,conv):
                layer.crop(accepted-k)
            end = 13+accepted
            require(int(kv.get_seq_length())==int(conv.get_seq_length())==end,'length')
            require(kv.keys.flatten().tolist()==list(range(end)) and torch.equal(kv.keys,-kv.values),'KV')
            for i,width in enumerate((4,9,2)):
                require(conv.conv_states[i].flatten().tolist()==list(range(end-width+128*i,end+128*i)), 'conv')
            require(float(conv.recurrent_states[0])==end-1,'recurrent')
            cases += 1
    print(cases,'synthetic KV, conv and recurrent crop boundaries verified')


def compression(path, modeling):
    # Qwen4 v5.27.1. Test raw 4-row grouping and actual cache, using a scalar mean as pooling.
    raw = modeling.read_bytes()
    require(sha(raw)=='6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce','modeling source')
    tree = ast.parse(raw)
    tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_compression_groups']
    require(len(tree.body)==1,'group definition')
    data = dict(torch=torch,F=torch.nn.functional)
    exec(compile(tree,str(modeling),'exec',flags=__future__.annotations.compiler_flag),data)
    prepare = data['prepare_compression_groups']
    _,_,compressed = classes(path)

    def advance(cache,start,end):
        mask = torch.arange(end+1)[None]
        inputs = torch.arange(start+1,end+1,dtype=torch.float32)[None,:,None]
        cache.update(inputs[:,None],-inputs[:,None])
        groups,tail = prepare(inputs,mask,4,cache.compression_tails.get('indexer'))
        cache.update_compressed_states(groups.mean(2),mask,end-start,4,tail=tail,groups=groups)

    def equal(left,right,count):
        require(torch.equal(left.compression_tails['indexer'],right.compression_tails['indexer']),'tail')
        a,b = left.compressed_states['indexer'],right.compressed_states['indexer']
        require(torch.equal(a[:,:count//4],b[:,:count//4]),'complete group')
        return torch.equal(a,b)

    cases = hidden = 0
    for start in range(12,16):
        for k in (1,2,3,4,8):
            for accepted in range(k+1):
                clean,spec = compressed(),compressed()
                advance(clean,0,start)
                advance(spec,0,start)
                spec.activate_past_recording()
                advance(spec,start,start+1+k)
                spec.crop(accepted-k)
                end = start+1+accepted
                for pos in range(start,end):
                    advance(clean,pos,pos+1)
                hidden += not equal(clean,spec,end)
                for pos in range(end,end+3):
                    advance(clean,pos,pos+1)
                    advance(spec,pos,pos+1)
                    spec.crop(0)
                    require(equal(clean,spec,pos+1),'following step')
                cases += 1
    print(cases,'group boundaries verified, masked pool differing at crop:',hidden)


if __name__=='__main__':
    run(Path(sys.argv[1]))
    if len(sys.argv)>2:
        compression(Path(sys.argv[1]), Path(sys.argv[2]))
