"""Count routed matmul MAC on actual dev forwards. Exclude from latency runs."""
import torch


def _capture(history):
    def record(module, args):
        x, ids, p = args
        assert x.shape == (len(ids),2048) and ids.shape == p.shape == (len(x),8)
        flat = ids.flatten().long()
        counts = torch.zeros(256,device=flat.device,dtype=torch.long)
        counts.scatter_add_(0,flat,torch.ones_like(flat))
        history.append(counts)
    return record


def _report(experts,history):
    dp = getattr(experts,'dp',experts)
    assert dp.count == 256 and history
    groups = [g.ids.long().tolist() for g in dp.groups]
    active = padded = unpacked = tokens = 0
    for counts in torch.stack(history).tolist():
        tokens += sum(counts)//8
        for group in groups:
            lengths = sorted((counts[e] for e in group),reverse=True)
            active += sum(lengths)
            for start in range(0,len(group),8):
                n = min(len(group)-start,8)
                padded += lengths[start]*n
                unpacked += n*int(lengths[start]>0)
    # Bank.experts projects gate/up once, then down separately per top-8 slot.
    bank_mac = 0
    if hasattr(experts,'bank'):
        bank = experts.bank
        assert not hasattr(bank,'left') and bank.gate.shape == bank.up.shape == bank.down.shape
        assert bank.gate.shape[-1] == 2048
        bank_mac = tokens*bank.gate.numel()*(2+8)
    unit = 3*512*2048
    return dict(calls=len(history),tokens=tokens,live=active,skipped=tokens*8-active,
                unpacked=unpacked,dp_useful_mac=active*unit,dp_executed_mac=padded*unit,
                bank_mac=bank_mac,executed_mac=padded*unit+bank_mac,
                counter_bytes=sum(t.nbytes for t in history),
                routed_bytes=sum(t.nbytes for t in experts.state_dict().values()))


def install(m):
    """Call finish once after dev. Only for DPExperts or J30 Hybrid."""
    experts = [layer.mlp.experts for layer in m.layers]
    histories = [[] for _ in experts]
    handles = [getattr(e,'dp',e).register_forward_pre_hook(_capture(h))
               for e,h in zip(experts,histories)]

    def finish():
        for handle in handles:
            handle.remove()
        rows = [_report(e,h) for e,h in zip(experts,histories)]
        histories.clear()
        assert len({(r['tokens'],r['calls']) for r in rows})==1
        total = {k:sum(r[k] for r in rows) for k in rows[0] if k not in ('tokens','calls')}
        return dict(layers=rows,tokens=rows[0]['tokens'],calls_per_layer=rows[0]['calls'],
                    executed_mac_per_token=total['executed_mac']/rows[0]['tokens'],**total)
    return finish


class RouteCost:
    def __init__(self,m):
        self.finish = install(m)
