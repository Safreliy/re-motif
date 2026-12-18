"""Evaluate text-only eager Qwen4 and selected routed replacements together."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from .metrics import score, aggregate


def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def track_zero_bits(module,i,log,device):
    bits = json.loads(Path("summaries/dp_plan_m8.json").read_bytes())[str(i)]
    zero = torch.tensor(bits,device=device)==0
    records = []
    log[str(i)] = records
    def hook(module,args):
        _,ids,p = args
        mask = zero[ids.long()]
        mass = p.double()
        records.append(dict(routes=ids.numel(),excluded=int(mask.sum()),
                            mass=float(mass.sum()),excluded_mass=float(mass[mask].sum())))
    return module.register_forward_pre_hook(hook)


def run_layers(t, documents, configs, make_bank, checkpoint=print, route_log=None):
    states = {"teacher":[t.embed(ids).cpu() for ids in documents]}
    for i in range(t.config.num_hidden_layers):
        layer = t.layer(i)
        source = layer.mlp.experts
        # Reuse one batch per identical history, including common compressed prefixes.
        # Every new batch is independent of its parent, even when paths diverge here.
        next_states = {}
        cache = {}
        for name,plan in {"teacher":{},**configs}.items():
            batch = states.get(name,states["teacher"])
            key = (id(batch),json.dumps(plan.get(i),sort_keys=True))
            if key not in cache:
                change = plan.get(i)
                hook = None
                if isinstance(change,dict) and "ple" in change:
                    from mosaic19.ple import encode,decode
                    bits = change["ple"]
                    def quantize_rows(module,args,rows):
                        packed,scale = encode(rows,bits)
                        return decode(packed,scale,bits)
                    hook = layer.ple.ple_embedding.ngram_embedding.register_forward_hook(quantize_rows)
                elif change is not None:
                    layer.mlp.experts = make_bank(change,i,source)
                if route_log is not None and name=="m8":
                    route_hook = track_zero_bits(layer.mlp.experts,i,route_log,t.device)
                cache[key] = [t.step(layer,h.to(t.device),ids).cpu()
                              for h,ids in zip(batch,documents,strict=True)]
                if route_log is not None and name=="m8":
                    route_hook.remove()
                if hook is not None:
                    hook.remove()
                layer.mlp.experts = source
            next_states[name] = cache[key]
        states = next_states
        del layer,source
        checkpoint(i)
    return states


def domain_plans():
    from .domain_capture import GROUPS
    configs = {}
    provenance = {}
    hashes = {}
    for name,extra in (("t4",[]),("t8",GROUPS["t4extra"]),("m8",GROUPS["prose"])):
        suffix = "" if not extra else "_"+name
        plan = Path(f"summaries/dp_plan{suffix}.json")
        meta = Path(f"summaries/dp_calibration{suffix}.json")
        bits,cal = json.loads(plan.read_bytes()),json.loads(meta.read_bytes())
        expected = list(map(str,GROUPS["t4"]+extra))
        configs[name] = {}
        for i in range(40):
            row = cal[str(i)]
            if row["docs"]!=expected or row["n"]!=256*len(expected):
                raise ValueError(f"{name} calibration documents L{i}")
            if row["bits"]!=bits[str(i)] or len(row["bits"])!=256 or set(row["bits"])-{0,2,3,4,5,6}:
                raise ValueError(f"{name} DP6 bits L{i}")
            if not 0<3*row["payload"]<=805502976:
                raise ValueError(f"{name} budget L{i}")
            path = Path("data/domain" if extra else "data")/f"L{i:02}_calibration.pt"
            if path not in hashes:
                hashes[path] = digest(path)
            if hashes[path]!=row["calibration_sha256"]:
                raise ValueError(f"{name} calibration SHA L{i}")
            configs[name][i] = dict(dp=6,subset=name)
        provenance[name] = dict(plan_sha256=digest(plan),metadata_sha256=digest(meta),docs=expected,
                                payload=sum(cal[str(i)]["payload"] for i in range(40)))
    return configs,provenance


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan",type=Path,help='JSON {"variant":{"0":"runs/...pt"}}')
    parser.add_argument("--tag",default="pilot")
    parser.add_argument("--data",type=Path,default=Path("data/dev.jsonl"))
    parser.add_argument("--limit",type=int,default=4)
    parser.add_argument("--prose",type=Path,help="Additional prose split, scored separately")
    parser.add_argument("--ple-only",type=int,nargs="+",choices=(1,2,3,4),
                        help="Extra variants with only requested PLE rows quantized")
    parser.add_argument("--sql",action="store_true",help="Include SQL development prompts")
    parser.add_argument("--domain",action="store_true",help="DP6 t4/t8/m8 calibration comparison")
    args = parser.parse_args()
    from tokenizers import Tokenizer
    from .teacher import Teacher
    from mosaic19.protocol.bootstrap import paired
    configs = json.loads(args.plan.read_bytes()) if args.plan else {}
    if args.domain:
        if args.plan or args.ple_only or args.sql or args.limit!=17 or not args.prose:
            parser.error("--domain requires --limit 17 --prose prose/data/dev.jsonl and no extra variants")
        configs,provenance = domain_plans()
    for bits in args.ple_only or []:
        configs[f"ple_q{bits}"] = {1:{"ple":bits}}
    t = Teacher()
    for name,plan in configs.items():
        assert name!="teacher" and plan and name.isidentifier()
        configs[name] = {int(k):v for k,v in plan.items()}
        assert all(i in range(t.config.num_hidden_layers) for i in configs[name])
    energy = None
    energy_file = Path("summaries/energy.json")
    replacements = [v for plan in configs.values() for v in plan.values()]
    if any(isinstance(v,dict) and v.get("upgrade") for v in replacements):
        energy = json.loads(energy_file.read_bytes())
        assert energy["split"]=="calibration"
    dp_layers = {str(i) for plan in configs.values() for i,v in plan.items() if v=={"dp":6}}
    if dp_layers:
        dp_path = Path("summaries/dp_plan.json")
        dp_meta = Path("summaries/dp_calibration.json")
        dp = json.loads(dp_path.read_bytes())
        meta = json.loads(dp_meta.read_bytes())
        for i in sorted(dp_layers,key=int):
            if len(dp[i])!=256 or dp[i]!=meta[i]["bits"] or set(dp[i])-{0,2,3,4,5,6}:
                raise ValueError(f"DP6 plan mismatch L{i}")
            if digest(f"data/L{int(i):02}_calibration.pt")!=meta[i]["calibration_sha256"]:
                raise ValueError(f"DP6 calibration SHA mismatch L{i}")
    def make_bank(path,i,source):
        if args.domain:
            from mosaic19.controls.packed import load_dp
            name = path["subset"]
            suffix = "" if name=="t4" else "_"+name
            return load_dp("model",i,device=t.device,plan=f"summaries/dp_plan{suffix}.json").eval()
        if path=={"dp":6}:
            from mosaic19.controls.packed import load_dp
            return load_dp("model",i,device=t.device).eval()
        if isinstance(path,dict):
            from mosaic19.inference.packed import Experts
            bits = path["bits"]
            upgrade = path.get("upgrade",0)
            assert bits in (2,3,4) and 0<=upgrade<=256 and (not upgrade or bits==2)
            selected = energy["order"][i][:upgrade] if upgrade else None
            return Experts(source.gate_up_proj,source.down_proj,bits,selected=selected).eval()
        from mosaic19.bank import Bank
        return Bank(path).eval()
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    docs = [json.loads(l) for l in args.data.read_text("utf-8-sig").splitlines()[:args.limit]]
    primary = len(docs)
    if args.prose:
        books = [json.loads(l) for l in args.prose.read_text("utf-8-sig").splitlines()]
        assert books and all(b["domain"]=="prose" and b["split"]==docs[0]["split"] for b in books)
        docs.extend(books)
    assert len(set(d["id"] for d in docs))==len(docs)
    documents = [torch.tensor(tok.encode(row["text"],add_special_tokens=False).ids[:256])[None,:]
                 for row in docs]
    assert len(set(tuple(ids[0].tolist()) for ids in documents))==len(docs)
    dest = Path("summaries")/f"network_{args.tag}"
    result = dict(data=digest(args.data),tokenizer=digest("model/tokenizer.json"),
                  configs=configs, sha256={p:digest(p) for p in sorted({v for v in replacements if isinstance(v,str)})})
    if args.domain:
        assert primary==17 and len(docs)==21 and all(d["split"]=="dev" for d in docs)
        assert all(x.numel()==256 for x in documents)
        result["domain_plans"] = provenance
    if energy is not None:
        result["energy_sha256"] = digest(energy_file)
    if dp_layers:
        result.update(dp_sha256=digest(dp_path),dp_calibration_sha256=digest(dp_meta))
    start = time.monotonic()
    def progress(i):
        print("layer",i,"seconds",round(time.monotonic()-start,3),flush=True)
    evaluation_count = len(documents)
    if args.sql:
        from mosaic19.adapters.sql import prompts, evaluate
        questions = prompts()
        assert questions and all(0<len(q["ids"])<=256 for q in questions)
        documents.extend(torch.tensor(q["ids"],dtype=torch.long)[None,:] for q in questions)
    log = {} if args.domain else None
    states = run_layers(t,documents,configs,make_bank,progress,log)
    if args.domain:
        result["m8_routes"] = log
    mixer,head = t.mixer(),t.head()
    if args.sql:
        logits = {name:torch.cat([head(mixer(h.to(t.device))[:,-1]).float().cpu()
                                 for h in batch[evaluation_count:]]) for name,batch in states.items()}
        result["sql"] = evaluate(questions,logits)
        del logits
        documents = documents[:evaluation_count]
    rows = []
    for j,ids in enumerate(documents):
        hidden = {k:mixer(batch[j].to(t.device)) for k,batch in states.items()}
        metrics = score(head,hidden,ids.to(t.device))
        token_sha256 = hashlib.sha256(ids.cpu().int().numpy().tobytes()).hexdigest()
        rows.append(dict(id=docs[j]["id"],domain=docs[j]["domain"],metrics=metrics,
                         token_sha256=token_sha256))
        if args.domain:
            rows[-1]["direct_kl_sum"] = {}
            for a,b in (("t4","t8"),("t4","m8"),("t8","m8")):
                direct = score(head,{"teacher":hidden[a],b:hidden[b]},ids.to(t.device))
                rows[-1]["direct_kl_sum"][a+"_to_"+b] = direct[b]["kl_sum"]
    def summarize(group):
        summary = {k:aggregate([r["metrics"][k] for r in group]) for k in states}
        intervals = {}
        for k in configs:
            pairs = [dict(id=r["id"],domain=r["domain"],targets=r["metrics"][k]["targets"],
                          nll_t=r["metrics"]["teacher"]["nll"],nll_s=r["metrics"][k]["nll"]) for r in group]
            intervals[k] = paired(pairs)
        return dict(rows=group,summary=summary,paired=intervals)
    result.update(summarize(rows[:primary]))
    if args.prose:
        result["prose"] = dict(data=digest(args.prose),**summarize(rows[primary:]))
        print("prose",result["prose"]["summary"],flush=True)
    result.update(seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved())
    dest.with_suffix(".json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result["summary"],flush=True)


if __name__=="__main__":
    main()
