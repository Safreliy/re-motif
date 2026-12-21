"""Build the sealed M-Q generation phase and the separately released NLL phase."""
import argparse
import hashlib
import json
from pathlib import Path

from mosaic22.external.e02_main import local_directory, write
from mosaic22.model.runtime import token_sha
from mosaic22.q_open.main_admission import SHA, read, require


ROOT = "E:/MosaicXXII"
JOINT_SHA = "39584cfa991fa28c0677cf8efe0b71048cfc8e6be9f22989f84384af269435a4"
REQUESTS_SHA = "f4f6c6d55f3004d298f4a2404220425144d3f6504b7579727ddda5ae9292edad"
LABELS_SHA = "a3da21b469968cd6906a609c6fc98f9d07d839f0149d29f717b845dfd8119232"
PROTOCOL_SHA = "6a3d99a3217f5e5334b75989a800219a7d523a102e1696143f91b7f6fe771a5d"
DOMAINS = {"sql": ("shared2001", "dp6"), "python": ("dp6", "shared2001"), "documents": ("shared2001", "dp6")}
CAPS = {"sql": 128, "python": 64, "documents": 64}
EOS = (248046, 248044)
FAMILIES = 30


def schedule():
    return [(arm, domain) for domain, arms in DOMAINS.items() for arm in arms]


def jsonl(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Unexpected {path.name} SHA")
    return [json.loads(line) for line in data.splitlines()]


def census(rows):
    expected = [f"sealed-{domain}-{i:02d}" for domain in DOMAINS for i in range(1, FAMILIES + 1)]
    by_id = {row["case_id"]: row for row in rows}
    require(len(rows) == len(by_id) == len(expected) and set(by_id) == set(expected), "Wrong sealed Q census")
    for key in expected:
        row = by_id[key]
        require(SHA.fullmatch(row["render_sha256"]) and row["input_ids"]
                and row["input_sha256"] == token_sha(row["input_ids"]), "Sealed prompt does not match canonical token digest")
    require(len({row["input_sha256"] for row in rows}) == len(expected), "Duplicate sealed Q inputs")
    return {key: by_id[key] for key in expected}


def verify_proof(proof):
    require(proof["stage"] == "M" and proof["decision"] == "GO" and proof["package"] == "Q"
            and proof["joint_sizing_sha256"] == JOINT_SHA and proof["protocol_sha256"] == PROTOCOL_SHA
            and proof["sealed_requests_sha256"] == REQUESTS_SHA and proof["sealed_labels_sha256"] == LABELS_SHA
            and proof["families_per_domain"] == FAMILIES
            and SHA.fullmatch(proof["runner_audit_sha256"]) and SHA.fullmatch(proof["operator_preflight_sha256"]),
            "No operative M-Q release proof")


def release_labels(path, joint, terminals, answer_bytes_sha):
    release, digest = read(path)
    require(release["decision"] == "GO" and release["package"] == "Q-reference-nll"
            and release["joint_sizing_sha256"] == JOINT_SHA and release["labels_sha256"] == LABELS_SHA
            and release["answer_tokens_sha256"] == answer_bytes_sha
            and SHA.fullmatch(release["independent_binding_sha256"])
            and set(release["generation_terminal_sha256"]) == set(joint["profiles_in_order"]),
            "Wrong post-generation reference release")
    for name in joint["profiles_in_order"]:
        terminal, _ = read(terminals[name], release["generation_terminal_sha256"][name])
        require(terminal["stage"] == "main" and terminal["package_id"] == f"Q-main-generation-{name}"
                and terminal["status"] in {"complete", "stopped"} and terminal["protocol_sha256"] == PROTOCOL_SHA,
                "Generation is not terminal for both arms")
    return digest


def jobs_for(generated, arm, domain, phase, references=None):
    rows = []
    for case_id, req in generated.items():
        if not case_id.startswith(f"sealed-{domain}-"):
            continue
        row = {**req, "domain": domain, "open": False, "model_arm": arm, "cap": CAPS[domain], "phase": phase,
               "mode": "nll" if phase == "reference_nll" else "main"}
        if phase == "reference_nll":
            ref = references[case_id]
            ids = ref["target_ids"]
            require(ref["input_sha256"] == req["input_sha256"] and ids
                    and not set(EOS).intersection(ids)
                    and ref["target_sha256"] == token_sha(ids)
                    and ref["combined_sha256"] == token_sha([*req["input_ids"], *ids]),
                    "Wrong paired reference answer binding")
            row.update(target_ids=ids, scored_tokens=len(ids), target_token_sha256=ref["target_sha256"],
                       combined_sha256=ref["combined_sha256"])
        rows.append(row)
    require(len(rows) == FAMILIES, "Unbalanced Q domain panel")
    return rows


def build_plan(arm, domain, phase, cases, deploy, profile_sha, prior_sha, cases_sha, proof_sha, release_sha=None):
    package = f"Q-main-{'generation' if phase == 'generation' else 'nll'}-{arm}-{domain}"
    stage = "main"
    prefix = f"{ROOT}/{local_directory(deploy)}"
    token_cap = CAPS[domain] if phase == "generation" else max(len(row["target_ids"]) for row in cases)
    prior_label = f"Q-open-{arm}-{domain}-{'pilot' if phase == 'generation' else 'nll-answer'}"
    command = ["D:/MosaicXI/env/Scripts/python.exe", "-IB", f"{prefix}/mosaic22/q_open/main_worker.py",
               "--root", ROOT, "--inputs", f"{ROOT}/S-open-v3/open",
               "--binding", f"{prefix}/profile-{arm}-{domain}.json", "--binding-sha256", profile_sha,
               "--cases", f"{prefix}/cases-{arm}-{domain}.json", "--cases-sha256", cases_sha,
               "--dev", f"{prefix}/proof.json", "--dev-sha256", proof_sha]
    plan = {"stage": stage, "package_id": package, "required_tokens": token_cap, "mode": "generation",
            "require_match": False, "planned_tasks": FAMILIES, "startup_s": 120, "timeout_s": 180,
            "series_s": 8400 if phase == "generation" else 3600, "q_phase": phase,
            "q_model_arm": arm, "q_domain": domain,
            "profile_sha256": profile_sha, "proof": f"{deploy}/proof.json", "proof_sha256": proof_sha,
            "protocol": f"{deploy}/mosaic22/protocol.json", "protocol_sha256": PROTOCOL_SHA,
            "prior": {"terminal": f"queue/{prior_label}/terminal.json", "sha256": prior_sha},
            "command": command, "tasks": cases}
    if release_sha is not None:
        plan["reference_nll"] = True
        plan["prior"]["manifest"] = f"Q-OPEN-d8131da-nll/manifest-{arm}-{domain}.json"
        plan["reference_release_sha256"] = release_sha
        # The worker needs only the authorization commitment and token-only records in its case file.
        plan["command"] += ["--checkpoint", f"{prefix}/reference-release.json", "--checkpoint-sha256", release_sha]
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("joint", "generation-sizing", "proof", "requests", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--deploy-relative", required=True)
    parser.add_argument("--phase", choices=("generation", "reference_nll"), required=True)
    parser.add_argument("--prior", nargs=3, action="append", required=True, metavar=("PROFILE_ID", "PROFILE", "TERMINAL"))
    parser.add_argument("--reference-release", type=Path)
    parser.add_argument("--reference-tokens", type=Path)
    parser.add_argument("--generation-terminal", nargs=2, action="append", metavar=("PROFILE_ID", "TERMINAL"))
    args = parser.parse_args()
    joint, _ = read(args.joint, JOINT_SHA)
    generation, _ = read(args.generation_sizing, joint["generation_receipt_sha256"])
    proof, proof_sha = read(args.proof)
    verify_proof(proof)
    require(joint["families_per_domain"] == FAMILIES and not joint["implicit_authorization"], "Q sizing is not fixed")
    priors = {name: (Path(profile), Path(terminal)) for name, profile, terminal in args.prior}
    require(len(args.prior) == len(priors) == len(schedule())
            and list(joint["profiles_in_order"]) == [f"{arm}-{domain}" for arm, domain in schedule()]
            and set(priors) == set(joint["profiles_in_order"]), "Missing same-profile open prior")
    is_nll = args.phase == "reference_nll"
    extras = (args.reference_release, args.reference_tokens, args.generation_terminal)
    release_sha = None
    references = None
    if is_nll:
        require(all(extras), "Reference release needs all six immutable generation terminals")
        terminals = {name: Path(path) for name, path in args.generation_terminal}
        require(len(terminals) == len(args.generation_terminal) == len(schedule()), "Wrong generation terminal census")
        # Validate the release and the generation terminal metadata before reading reference tokens.
        release, _ = read(args.reference_release)
        release_sha = release_labels(args.reference_release, joint, terminals, release["answer_tokens_sha256"])
        ref_rows = jsonl(args.reference_tokens, release["answer_tokens_sha256"])
        references = {r["case_id"]: r for r in ref_rows}
        require(len(references) == len(ref_rows) == len(DOMAINS) * FAMILIES, "Wrong NLL answer census")
    else:
        require(not any(extras), "Generation package cannot receive reference answers or release")
    prompts = census(jsonl(args.requests, REQUESTS_SHA))
    require(references is None or references.keys() == prompts.keys(), "NLL answer families differ from generation")
    packages = []
    for arm, domain in schedule():
        name = f"{arm}-{domain}"
        profile, terminal_path = priors[name]
        prior_stage = "bounded" if is_nll else "pilot"
        prior_evidence = joint["nll_profiles"][name] if is_nll else None
        terminal, prior_sha = read(terminal_path, prior_evidence["terminal_sha256"] if is_nll
                                  else generation["profiles"][name]["terminal_sha256"])
        profile_sha = hashlib.sha256(profile.read_bytes()).hexdigest()
        require(terminal["stage"] == prior_stage and terminal["status"] == "complete"
                and not (terminal["missing"] or terminal["timeouts"]) and terminal["profile_sha256"] == profile_sha
                and terminal["protocol_sha256"] == PROTOCOL_SHA and terminal["timeout_s"] == 180
                and terminal["package_id"] == f"Q-open-{name}-{'nll-answer' if is_nll else 'pilot'}"
                and len(terminal["receipts"]) == 3, "Changed open prior for the main profile")
        packages.append((arm, domain, profile_sha, prior_sha, jobs_for(prompts, arm, domain, args.phase, references)))
    args.out.mkdir(parents=True, exist_ok=True)
    for arm, domain, profile_sha, prior_sha, cases in packages:
        name = f"{arm}-{domain}"
        case_sha = write(args.out / f"cases-{name}.json", cases)
        plan = build_plan(arm, domain, args.phase, cases, args.deploy_relative, profile_sha, prior_sha, case_sha,
                          proof_sha, release_sha)
        print(name, write(args.out / f"manifest-{name}.json", plan))


if __name__ == "__main__":
    main()
