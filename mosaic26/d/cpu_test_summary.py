"""Recompute the frozen Olala CPU contrasts locally and export only aggregates."""
import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from . import summarize
from .freeze import METRIC, write
from .weights import HEADER_SHA, sha

ANALYSIS_SHA = "2bf080f8ddd85b9d71a3ed0ec067a561855081f02e891057ff9bc014dc52e538"


def read_checked(path, expected, label):
    if sha(path) != expected:
        raise ValueError(f"{label} SHA mismatch")
    return json.loads(path.read_bytes())


def collect(args):
    release = read_checked(args.release, args.release_sha, "C release")
    binding = read_checked(args.binding, args.binding_sha, "CPU binding")
    panel = read_checked(args.run_dir / "cpu-panel-receipt.json", args.receipt_sha, "CPU panel receipt")
    analysis = read_checked(args.analysis_lock, ANALYSIS_SHA, "Frozen analysis")
    if sha(Path(summarize.__file__)) != analysis["files_sha256"]["mosaic26/d/summarize.py"]:
        raise ValueError("Executable statistics differ from frozen analysis")
    selections = {}
    for family, path in (("native", args.native_selection), ("a", args.a_selection)):
        digest = analysis["files_sha256"][f"mosaic26/d/results/selection-{family}.json"]
        if release["selections"][f"{family}_sha256"] != digest:
            raise ValueError("CPU release differs from frozen CUDA selections")
        selections[family] = read_checked(path, digest, f"{family} selection")

    ordered = list(selections["native"]["arms"]) + [
        name for name in selections["a"]["arms"] if name != "native"
    ]
    identity = panel["identity"]
    if (release["status"] != "approved_local_cpu" or release["operator"] != "C"
            or panel["status"] != "complete" or release["arm_order"] != ordered or len(ordered) != 22
            or list(panel["outputs_sha256"]) != ordered
            or binding["release_sha256"] != args.release_sha
            or identity["test_binding"] != {"release_sha256": args.release_sha, "binding_sha256": args.binding_sha}
            or (identity["plan_sha256"], identity["documents_sha256"])
            != (binding["plan_sha256"], binding["documents_sha256"])
            or identity["device"] != "cpu" or identity["tiled"] is not True
            or identity["model_header_sha256"] != HEADER_SHA
            or identity["runtime"] != release["execution"]["torch"]
            or identity["panel_sha256"] != release["code_sha256"]["mosaic26/d/cpu_panel.py"]):
        raise ValueError("CPU result receipt differs from the bound release")

    test = release["test"]
    geometry = analysis["tokenization"]
    if (test["documents"] != 24 or test["prefix_tokens"] != geometry["tokens_per_document"]
            or test["score_from"] != geometry["score_from"]
            or test["targets"] != test["documents"] * (test["prefix_tokens"] - test["score_from"])):
        raise ValueError("CPU test scoring geometry differs from frozen analysis")
    reference_docs = None
    runs = {}
    for name in ordered:
        path = args.run_dir / f"{name}.jsonl"
        if sha(path) != panel["outputs_sha256"][name]:
            raise ValueError(f"CPU score SHA mismatch for {name}")
        meta, final, docs, _ = summarize.read_run(path)
        row_list = list(docs)
        if reference_docs is None:
            reference_docs = row_list
        if (meta["split"] != "test" or meta["device"] != "cpu" or meta["tiled"] is not True
                or meta["cpu_shared_panel"] is not True or meta["torch"] != identity["runtime"]
                or meta["arm"] != name or final["arm"] != name
                or meta["metric"] != METRIC or meta["header_sha256"] != HEADER_SHA
                or meta["plan_sha256"] != identity["plan_sha256"]
                or meta["documents_sha256"] != identity["documents_sha256"]
                or final["tokens"] != test["targets"]
                or len(docs) != test["documents"] or row_list != reference_docs
                or any(count != test["prefix_tokens"] - test["score_from"] or not math.isfinite(loss)
                       for count, loss in docs.values())
                or not math.isclose(final["ppl"], math.exp(final["nll_sum"] / final["tokens"]),
                                    rel_tol=1e-12, abs_tol=0.0)):
            raise ValueError(f"CPU score geometry or identity differs for {name}")
        runs[name] = {key: final[key] for key in
                      ("nll_sum", "tokens", "ppl", "modeled_file_bytes",
                       "replaced_native_bytes", "patch_file_bytes")}

    groups = {}
    with TemporaryDirectory(prefix="olala-local-contrast-") as directory:
        for family, selection in selections.items():
            table = Path(directory) / f"{family}.json"
            write(table, selection["contrast_table"])
            output = summarize.summarize(SimpleNamespace(
                runs=[args.run_dir / f"{name}.jsonl" for name in selection["arms"]],
                comparisons=table, repetitions=analysis["document_bootstrap"]["replicates"],
            ))
            groups[family] = dict(primary_contrast=selection["primary_contrast"],
                                  contrasts=output["contrasts"])

    return dict(schema="mosaic26-olala-cpu-test-summary-v1", split="test", backend="cpu", tiled=True,
                release_sha256=args.release_sha, binding_sha256=args.binding_sha,
                plan_sha256=identity["plan_sha256"], windows_sha256=identity["documents_sha256"],
                panel_receipt_sha256=args.receipt_sha, analysis_lock_sha256=ANALYSIS_SHA,
                summarizer_sha256=sha(Path(__file__)), selection_sha256=release["selections"],
                documents=test["documents"], targets_per_condition=test["targets"],
                arm_order=ordered, runs=runs, families=groups,
                timing=dict(elapsed_seconds=panel["response_seconds"], head_seconds=panel["head_seconds"],
                            peak_rss_kib=panel["peak_rss_kib"], head_executions=panel["head_executions"],
                            physical_layer_executions=sum(len(row["executions"]) for row in panel["physical_layers"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "release", "binding", "analysis-lock", "native-selection", "a-selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("release-sha", "binding-sha", "receipt-sha"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    write(args.output, collect(args))
    print(sha(args.output))


if __name__ == "__main__":
    main()
