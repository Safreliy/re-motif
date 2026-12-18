"""At most one third of source bytes. Keep 3-bit tail and test fewer centres with 4-bit priority."""
import argparse
import gc
import torch
from .run import main


def sweep():
    p=argparse.ArgumentParser()
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--data',default='data')
    p.add_argument('--tag',default='_ab')
    p.add_argument('--seed',type=int,default=1901)
    a=p.parse_args()
    for k, high in [(192,80),(176,131),(166,163),(208,31)]:
        payload=k*(1228800+2048)+high*393216+6144
        assert payload<=805502976//3
        gc.collect()
        torch.cuda.empty_cache()
        main(['--k',str(k),'--q4',str(high),'--lr','0.003','--steps','128',
              '--layer',str(a.layer),'--seed',str(a.seed),'--data',a.data,
              '--limit','32768','--tag',a.tag])


if __name__=='__main__':
    sweep()
