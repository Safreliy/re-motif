"""Seal the approved open Q generation profiles. Keep prompts and answers out of Git."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

COMMIT = "d8131da"
GOVERNING = "mosaic22/protocol.json"
LOCK = "mosaic22/q_open/protocol.json"
ANSWER_SHA = "4acd01b897ca507116d3656938921a9a12884ab36d41352450beb9b82ec703ec"
DOMAINS = ("sql", "python", "documents")
ARMS = ("shared2001", "dp6")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "requests", "proof", "smoke"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", choices=("short", "pilot", "nll"), required=True)
    parser.add_argument("--prior-dir", type=Path)
    parser.add_argument("--answer-tokens", type=Path)
    parser.add_argument("--generation-summary", type=Path)
    opt = parser.parse_args()
    base = f"Q-OPEN-d8131da-{opt.stage}"
    meta = opt.dest / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    paths = (GOVERNING, LOCK, "mosaic22/q_open/plan.py", "mosaic22/q_open/worker.py",
             "mosaic22/c_spec/worker.py", "mosaic22/model/runtime.py", "mosaic22/model/target.py",
             "mosaic22/model/smoke.py", "mosaic22/model/worker.py", "mosaic22/draft/verify.py")
    files = {path: git_blob(COMMIT, path) for path in paths}
    if not sha(files["mosaic22/q_open/worker.py"]).startswith("4494d605"):
        raise RuntimeError("The Conductor approved a different Q worker")
    if not sha(files[LOCK]).startswith("94686110") or not sha(files["mosaic22/q_open/plan.py"]).startswith("3184d36e"):
        raise RuntimeError("Q plan or protocol differs from independently checked version")
    requests = opt.requests.read_bytes()
    if sha(requests) != json.loads(files[LOCK])["requests_sha256"]:
        raise RuntimeError("Q open requests SHA did not match the quality lock")
    for path in OPS:
        path = f"mosaic22/ops/{path}"
        files[path] = Path(path).read_bytes()
    files["proof.json"] = opt.proof.read_bytes()
    for path, data in files.items():
        local = meta / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
    fixture = meta / "requests.jsonl"
    fixture.write_bytes(requests)
    candidate_profiles = [(arm, domain) for domain in DOMAINS for arm in ARMS]
    if opt.stage == "nll":
        if opt.answer_tokens is None or opt.generation_summary is None:
            raise RuntimeError("Answer NLL requires the auditor's token fixture and completed generation")
        generation_raw = opt.generation_summary.read_bytes()
        generation = json.loads(generation_raw)
        if generation["stage"] != "pilot" or any(
            generation["arms"].get(f"{arm}-{domain}", {}).get("status") != "complete"
            or len(generation["arms"][f"{arm}-{domain}"]["cases"]) != 3
            for arm, domain in candidate_profiles
        ):
            raise RuntimeError("Incomplete matched generation panel")
        if sha(opt.answer_tokens.read_bytes()) != ANSWER_SHA:
            raise RuntimeError("Answer fixture has a different SHA")
        files["generation-binding.json"] = as_json({
            "generation_summary_sha256": sha(generation_raw), "answer_tokens_sha256": ANSWER_SHA,
        })
    if opt.stage == "pilot":
        if opt.prior_dir is None:
            raise RuntimeError("Q pilot requires matched short predecessors")
        domain_pass = {}
        for domain in DOMAINS:
            prior_cases = []
            for arm in ARMS:
                prior = json.loads((opt.prior_dir / f"{arm}-{domain}/terminal.json").read_bytes())
                prior_cases.append(prior["status"] == "complete")
            domain_pass[domain] = all(prior_cases)
        candidate_profiles = [(arm, domain) for arm, domain in candidate_profiles if domain_pass[domain]]
        files["omissions.json"] = as_json(
            {domain: "One or both corresponding short profiles did not complete"
             for domain in DOMAINS if not domain_pass[domain]}
        )
    for arm, domain in candidate_profiles:
        suffix = f"{arm}-{domain}"
        profile = f"profile-{suffix}.json"
        files[profile] = as_json({"commit": COMMIT, "model": arm, "domain": domain,
                                  "requests_sha256": sha(requests), "smoke_sha256": sha(opt.smoke.read_bytes()),
                                  "code_sha256": {path: sha(files[path]) for path in paths}})
        (meta / profile).write_bytes(files[profile])
        out = (opt.dest / suffix).resolve()
        args = [sys.executable, "-B", "-m", "mosaic22.q_open.plan", "--out", str(out),
                "--profile", profile, "--proof", "proof.json", "--protocol", GOVERNING,
                "--quality-lock", LOCK, "--requests", "requests.jsonl", "--stage", opt.stage,
                "--domain", domain, "--model-arm", arm, "--startup-s", "120",
                "--series-s", "900", "--planned-tasks", "3"]
        if opt.stage == "pilot":
            prior_file = (opt.prior_dir / suffix / "terminal.json").resolve()
            args += ["--prior-terminal", str(prior_file)]
        if opt.stage == "nll":
            args += ["--answer-tokens", str(opt.answer_tokens.resolve()), "--answer-tokens-sha256", ANSWER_SHA]
        subprocess.run(args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        label = "nll-answer" if opt.stage == "nll" else opt.stage
        package = f"Q-open-{arm}-{domain}-{label}"
        plan = json.loads((out / (package + ".json")).read_bytes())
        cases = f"cases-{suffix}.json"
        files[cases] = (out / (package + ".cases.json")).read_bytes()
        plan["protocol"] = f"{base}/{GOVERNING}"
        plan["proof"] = f"{base}/proof.json"
        prefix = f"{ROOT}/{base}"
        plan["command"][2] = f"{prefix}/mosaic22/q_open/worker.py"
        values = {"--inputs": f"{ROOT}/S-open-v3/open", "--binding": f"{prefix}/{profile}",
                  "--dev": f"{prefix}/{LOCK}", "--cases": f"{prefix}/{cases}"}
        for flag, value in values.items():
            plan["command"][plan["command"].index(flag) + 1] = value
        files[f"manifest-{suffix}.json"] = as_json(plan)
    if not candidate_profiles:
        print("No paired admitted profiles")
        return
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (base + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print("build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()
