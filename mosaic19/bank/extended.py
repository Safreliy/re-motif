"""Companion diagnostics only, not used in selection."""
import argparse
import gc
import torch
from .run import main as train


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--layers',type=int,nargs='+',default=[0,3,20])
    args=p.parse_args()
    for layer in args.layers:
        gc.collect()
        torch.cuda.empty_cache()
        train(['--layer',str(layer),'--dp6','--diagonal-control','--tag','_b7full',
               '--seed','1901','--lr','0.003','--steps','128','--limit','32768',
               '--data','data/full'])


if __name__=='__main__':
    main()
