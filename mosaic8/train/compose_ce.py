"""Build the C/E component of runtime.compose, using development summaries only.

Run from the experiment root. The plan SHA is calculated over LF-terminated
UTF-8 bytes. Additional controls never enter primary selection.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .plan import build


DOMAINS = ("pg","fiqa")
SEEDS = [81,82,83]
CYCLES = [[f"ce/{d}5r/{m}_contrast" for d in DOMAINS] for m in ("both","random_gain")]


def matched_controls(report):
    controls = []
    for d in DOMAINS:
        # Isolate routing, gains, the independent branch, and equal-size LoRA.
        controls.extend(f"ce/{d}5r/{m}_contrast" for m in ("address","gain","random"))
        controls.extend(f"ce/{d}9/{m}" for m in ("paired","independent","lora"))
    controls += ["ce/pg4/scale","ce/pg4/shift","ce/fiqa6r/axes_only","ce/fiqa6r/lora"]
    # Same twelve layers as the FiQA deployment control and quarter-size alternative.
    controls += ["ce/fiqa11r/axes_only","ce/fiqa11r/axes","ce/fiqa11r/axes_random"]
    for d in DOMAINS:
        winner = report["selection"][d]["address"]
        run = winner["run"]
        method = winner["method"]
        if method=="axes":
            controls += [run+"/axes_only",run+"/scale",run+"/lora"]
            random_run = "ce/fiqa6rand" if run=="ce/fiqa6r" else run
            controls.append(random_run+"/axes_random")
        elif method=="mixed":
            controls.append(run+"/scale")
            random_run = "ce/fiqa6rand" if run=="ce/fiqa6r" else run
            controls.append(random_run+"/mixed_random")
        elif winner["stem"]!="both_contrast":
            raise ValueError("define matched controls for "+winner["stem"])
    return list(dict.fromkeys(controls))


def write(path,data):
    b = (json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode()
    path.write_bytes(b)
    return hashlib.sha256(b).hexdigest()


def add_q2(plan,packed,pack_sha):
    for method in ("axes_only","lora"):
        for seed in SEEDS:
            original = f"ce/fiqa6r/{method}.{seed}.pt"
            variants = {x["bits"]:x for x in packed["runs"][original]}
            baseline = plan["paths"][original]
            if baseline["sha256"]!=variants[16]["sha256"]:
                raise ValueError("packed control came from a different map")
            baseline["roles"].append("exploratory_fp16_source")
            baseline["expected_fiqa_dev_sha256"] = variants[16]["ranks_sha256"]
            item = variants[2]
            p = item["path"].replace("\\","/")
            plan["paths"][p] = dict(domain="fiqa",method=method,seed=seed,
                group=baseline["group"],sha256=item["sha256"],bytes=item["bytes"],
                roles=["exploratory_q2"],summary_sha256=pack_sha,
                expected_fiqa_dev_sha256=item["ranks_sha256"],source=original,bits=2)
            plan["sequence"].append(p)


def export(report,packed,pack_sha,folder):
    if report["seeds"]!=SEEDS:
        raise ValueError("C/E needs the prespecified three seeds")
    controls = matched_controls(report)
    plan = build(report,controls,cycles=CYCLES)
    add_q2(plan,packed,pack_sha)
    table = defaultdict(list)
    paths = plan["paths"]
    for path,entry in paths.items():
        key = entry.get("source",path).rsplit(".",2)[0]
        run,stem = key.rsplit("/",1)
        suffix = "_q2" if "bits" in entry else ""
        name = "ce_"+run.split("/")[-1]+"_"+stem+suffix
        roles = entry["roles"]
        if "address" in roles:
            role = "primary"
        elif "lora" in roles:
            role = "lora_control"
        elif key in CYCLES[0] and not suffix:
            role = "additional_confirmatory"
        elif "control" in roles:
            role = "matched_control"
        else:
            role = "exploratory"
        if key in CYCLES[0] and not suffix:
            roles.append("secondary_english_interaction")
        if key in CYCLES[1] and not suffix:
            roles.append("exploratory_random_interaction")
        entry.update(variant=name,selection_role=role,stem=stem+suffix)
        table[name].append(path)
    file = folder/"ce_sequence.json"
    plan_sha = write(file,plan)
    command = "python -m mosaic8.train.swap --plan "+file.as_posix()
    base = dict(id="ce_base",domains=list(DOMAINS),role="baseline",seeds=[],
        comparison="BGE original index, query batch 64, character-length order, dynamic padding to longest, limit 96",
        inputs=[file.as_posix(),"mosaic8/train/swap.py","mosaic8/train/__main__.py",
                "mosaic8/train/maps.py","mosaic8/train/codec.py","ce/groups/groups.json",
                "ce/groups/contrast.pt","ce/verified_cycle.json"],
        sha256={file.as_posix():plan_sha,
                "ce/groups/contrast.pt":"4ebfa56009c68473ed1a0907ef511db7f4afd2a6983ae70740348a77036fae4d"})
    variants = [base]
    for name,files in table.items():
        v = paths[files[0]]
        if sorted(paths[p]["seed"] for p in files)!=SEEDS:
            raise ValueError("wrong map count "+name)
        parent = Path(files[0]).parent.as_posix()
        hashes = {p:paths[p]["sha256"] for p in files}
        report_file = "ce/qpack/pack.json" if "bits" in v else parent+"/summary.json"
        hashes[report_file] = v["summary_sha256"]
        required = list(hashes)
        if "bits" not in v:
            required += [parent+"/pairs.jsonl"]
            required += [f"{parent}/schedule.{seed}.json" for seed in SEEDS]
        variants.append(dict(id=name,domains=list(DOMAINS),map_domain=v["domain"],
            seeds=SEEDS,role=v["selection_role"],roles=v["roles"],inputs=required,
            sha256=hashes,bytes=[paths[p]["bytes"] for p in files],
            comparison="Same fixed indexes and query batches as ce_base; matched seed; evaluate both domains and EN/RU slices"))
    primary = {d:{k:report["selection"][d][k] for k in ("address","lora")} for d in DOMAINS}
    manifest = dict(variants=variants,
        commands=[command+" --out ce/official --split test --labeled --repeats 20"],
        preview=command+" --out ce/preview --repeats 20",
        protocol="C/E: mean development nDCG@10 on fixed indexes across seeds 81,82,83, then Recall@50 then smaller actual map. Single primary and single LoRA per domain. Report mean within-query seed deltas, paired 95% cluster bootstrap and separate seed dispersion.",
        primary=primary,sequence_sha256=plan_sha,
        additional_confirmatory="CE5r both_contrast EN interaction on both domains as stated in ADDENDUM.md. Include both terms, returns, Recall@50, BGE and dispersion. Additional role applies even to a primary map.",
        exploratory="CE5r random_gain_contrast interaction and difference of interactions. Equal-size paired vs independent vs LoRA. All other auxiliary controls and language slices.",
        q2="Exploratory FiQA CE6r axes_only and LoRA, Q2 vs respective FP16, Q2 pair and all vs ce_base. Same fixed index. Report both metrics with paired intervals. Q2 stored only; decode on CPU then bake ordinary FP16.",
        repeats="Return to each PG map after swapping in the FiQA map, including both matched CE5r cycles. Return to BGE last. Exclude repeated runs from statistical counts.")
    if len(variants)-1 != len(paths)//3:
        raise ValueError("variant count mismatch")
    write(folder/"ce_selection.json",manifest)
    return plan,manifest


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--pack",type=Path,default=Path("ce/qpack/pack.json"))
    parser.add_argument("--out",type=Path,default=Path("mosaic8/train/plans"))
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    s = args.pack.read_bytes()
    plan,manifest = export(json.loads(args.report.read_text(encoding="utf-8")),
                           json.loads(s),hashlib.sha256(s).hexdigest(),args.out)
    print(manifest["sequence_sha256"],len(plan["paths"]),"maps,",len(plan["sequence"])+2,"steps")
    print(manifest["preview"])
