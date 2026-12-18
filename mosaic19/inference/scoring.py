"""Document-level metrics for paired teacher comparisons."""
import hashlib
import torch
from torch.nn import functional as F


def check_document(doc,split):
    if doc['split'] != split or hashlib.sha256(doc['text'].encode()).hexdigest() != doc['sha256']:
        raise ValueError(f"Unexpected split or SHA-256 for document {doc['id']}")


def score(head,h,ids):
    if ids.shape != (1,len(h)+1) or len(h)==0:
        raise ValueError("Expected one unpadded document, last hidden state omitted")
    nll = correct = 0
    for i in range(0,len(h),32):
        logits = head(h[i:i+32]).float()
        target = ids[0,i+1:i+33]
        nll += F.cross_entropy(logits,target,reduction='sum').item()
        correct += (logits.argmax(-1)==target).sum().item()
    return dict(nll=nll,targets=len(h),correct=correct,
                token_sha256=hashlib.sha256(ids.cpu().int().numpy().tobytes()).hexdigest())
