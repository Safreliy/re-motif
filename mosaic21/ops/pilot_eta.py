"""Verify complete RUN-02 pilot pairs and project GPU runtime by domain."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


ARMS = ("shared2001", "dp6")
DOMAINS = ("sql", "python", "documents")


def percentile(values, proportion):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * proportion
    lower = int(rank)
    return ordered[lower] + (rank - lower) * (
        ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]
    )


def timing(rows, budget):
    durations = [row["elapsed_s"] for row in rows]
    if not durations or any(s < 0 for s in durations):
        raise ValueError("invalid or empty timing rows")
    decode = [(len(row["output_ids"]) - 1, row["elapsed_s"] - row["ttft_s"])
              for row in rows if len(row["output_ids"]) > 1]
    if not decode or any(seconds <= 0 for _, seconds in decode):
        raise ValueError("invalid or empty decode timings")
    average = statistics.mean(durations)
    cap = statistics.mean(row["ttft_s"] for row in rows) + (
        budget - 1
    ) * sum(seconds for _, seconds in decode) / sum(count for count, _ in decode)
    return dict(tasks=len(rows), statuses=dict(Counter(row["status"] for row in rows)),
                stops=dict(Counter(row["stop"] for row in rows)),
                output_tokens=sum(len(row["output_ids"]) for row in rows),
                gpu_seconds=sum(durations), seconds_per_task=average,
                p50_task_seconds=statistics.median(durations),
                p95_task_seconds=percentile(durations, .95),
                capped_task_seconds_at_observed_rate=cap)


def summarize(snapshot, prompt_file, per_domain):
    package = "run02-open"
    queue = snapshot / "queue" / package
    watchdog = json.loads((queue / "watchdog.json").read_bytes())
    if watchdog["state"] != "done" or watchdog["rc"] != 0:
        raise ValueError("pilot did not complete")
    prompts = {}
    for line in prompt_file.read_text().splitlines():
        task = json.loads(line)
        if task["id"] in prompts:
            raise ValueError("duplicate task ID")
        prompts[task["id"]] = task
    if Counter(row["domain"] for row in prompts.values()) != dict.fromkeys(DOMAINS, 12):
        raise ValueError("expected 12 pilot tasks per domain")

    arms = {}
    for arm in ARMS:
        receipt = json.loads((queue / arm / "receipt.json").read_bytes())
        if receipt["rc"] != 0 or receipt["plan_sha256"] != watchdog["plan_sha256"]:
            raise ValueError(f"{arm} receipt mismatch")
        rows = {}
        for file in sorted((snapshot / "results" / package / arm).glob("task-*.json")):
            row = json.loads(file.read_bytes())
            task = prompts[row["id"]]
            if (row["arm"] != arm or row["id"] in rows or
                    row["token_sha256"] != task["token_sha256"]):
                raise ValueError(f"{arm} output binding")
            rows[row["id"]] = row
        if rows.keys() != prompts.keys():
            raise ValueError(f"{arm} does not cover the frozen pilot")
        domains = {}
        for domain in DOMAINS:
            tasks = [task for task in prompts.values() if task["domain"] == domain]
            [budget] = {task["max_new_tokens"] for task in tasks}
            domains[domain] = timing([rows[task["id"]] for task in tasks], budget)
        observed_seconds = sum(domain["gpu_seconds"] for domain in domains.values())
        overhead = receipt["seconds"] - observed_seconds
        if overhead < 0:
            raise ValueError(f"{arm} negative overhead")
        arms[arm] = dict(domains=domains, receipt_seconds=receipt["seconds"],
                         startup_and_io_seconds=overhead,
                         projected_seconds=overhead + per_domain * sum(
                             domain["seconds_per_task"] for domain in domains.values()
                         ),
                         projected_cap_seconds_at_observed_rate=overhead + per_domain * sum(
                             domain["capped_task_seconds_at_observed_rate"] for domain in domains.values()
                         ))
    return dict(tasks_per_domain=per_domain, arms=arms,
                paired_projection_seconds=sum(arm["projected_seconds"] for arm in arms.values()),
                paired_cap_projection_seconds_at_observed_rate=sum(
                    arm["projected_cap_seconds_at_observed_rate"] for arm in arms.values()
                ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("prompts", type=Path)
    cli.add_argument("--tasks-per-domain", type=int, default=100)
    args = cli.parse_args()
    if args.tasks_per_domain < 1:
        cli.error("--tasks-per-domain must be positive")
    print(json.dumps(summarize(args.snapshot, args.prompts, args.tasks_per_domain),
                     indent=2, sort_keys=True))
