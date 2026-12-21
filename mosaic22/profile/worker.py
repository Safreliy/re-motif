"""Fixed-decode J30 A pilot with independent batch inputs and CUDA/CPU profiling."""
import argparse
from collections import deque
import subprocess
import threading
from contextlib import redirect_stdout, nullcontext
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, token_sha

EOS = {248044, 248046}


def publish(row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def percentile(values, proportion):
    order = sorted(values)
    rank = (len(order) - 1) * proportion
    left = int(rank)
    return order[left] + (order[min(left + 1, len(order) - 1)] - order[left]) * (rank - left)


class GpuSamples:
    """Approximate board energy with steady 200 ms nvidia-smi power sampling."""

    def __init__(self):
        self.observed = deque(maxlen=15000)
        self.process = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.width.current",
             "--format=csv,noheader,nounits", "--loop-ms=200"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="ascii",
        )
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.process.stdout:
            now = time.perf_counter()
            try:
                sample = [float(field.strip()) for field in line.split(",")]
            except ValueError:
                continue
            if len(sample) == 5:
                self.observed.append((now, sample))

    def summarize(self, start, end):
        rows = [sample for clock, sample in tuple(self.observed) if start <= clock <= end]
        if len(rows) < 2:
            return {"energy_j": None, "power_samples": len(rows)}
        power = statistics.mean(row[0] for row in rows)
        return {"energy_j": power * (end - start), "power_w_mean": power,
                "power_samples": len(rows), "host_board_peak_mib": max(row[1] for row in rows),
                "gpu_utilization_pct_mean": statistics.mean(row[2] for row in rows),
                "pcie_link": sorted({tuple(row[3:]) for row in rows})}

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=5)


class Inference:
    def __init__(self, loaded, sampler):
        import torch

        self.torch = torch
        self.model, self.head, _, self.bench, _, _, _ = loaded
        self.sampler = sampler
        self.single_attention = self.bench.hf.eager_attention_forward

    def attention(self, module, query, *args, **kwargs):
        backend = self.single_attention if query.shape[2] == 1 else self.bench.head_sliced
        return backend(module, query, *args, **kwargs)

    def decode(self, prefixes, steps, profile=False, baseline=False):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = self.bench.telemetry()
        markers = [torch.cuda.Event(enable_timing=True) for _ in range(steps + 1)]
        profiler = (torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, with_stack=False, profile_memory=False,
        ) if profile else nullcontext())
        clocks = []
        previous = time.perf_counter()
        with torch.inference_mode(), patch.object(
            self.bench.hf, "eager_attention_forward", self.attention
        ), profiler as capture:
            with torch.profiler.record_function("J30 prefill and first token"):
                cache = None
                ids = torch.tensor(prefixes, dtype=torch.long, device="cuda")
                for piece in ids.split(256, dim=1):
                    output = self.model(input_ids=piece, cache=cache, use_cache=True)
                    cache = output.cache
                token = self.head(output.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                # A GPU synchronization makes TTFT observable without a copy at each step.
                torch.cuda.synchronize()
                first = time.perf_counter()
            tokens = [token]
            markers[0].record()
            with torch.profiler.record_function("J30 fixed decode"):
                for step in range(steps):
                    clock = time.perf_counter()
                    output = self.model(input_ids=token, cache=cache, use_cache=True)
                    cache = output.cache
                    token = self.head(output.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                    tokens.append(token)
                    markers[step + 1].record()
                    clocks.append(time.perf_counter() - clock)
            torch.cuda.synchronize()
            finish = time.perf_counter()
        actual = torch.cat(tokens, dim=1).tolist()
        ms = [markers[index].elapsed_time(markers[index + 1]) for index in range(steps)]
        if int(cache.get_seq_length()) != len(prefixes[0]) + steps:
            raise RuntimeError("Fixed KV sequence length mismatch")
        record = {
            "batch": len(prefixes), "ttft_s": first - previous, "decode_s": finish - first,
            "decode_tps": steps * len(prefixes) / (finish - first),
            "p50_device_step_ms": statistics.median(ms), "p95_device_step_ms": percentile(ms, 0.95),
            "p50_cpu_dispatch_ms": 1000 * statistics.median(clocks),
            "p95_cpu_dispatch_ms": 1000 * percentile(clocks, 0.95),
            "device_step_ms": ms, "before": before, "after": self.bench.telemetry(),
            "eos_counts": [sum(t in EOS for t in seq) for seq in actual],
            "token_sha256": [token_sha(seq) for seq in actual], "kv": self.bench.cache_bytes(cache),
            "gpu_sample": self.sampler.summarize(previous, finish),
            "profile_instrumented": profile, "arm": "sequential" if baseline else "batched",
        }
        if capture is not None:
            rows = capture.key_averages()
            for field in ("self_cpu_time_total", "self_device_time_total"):
                largest = sorted(rows, key=lambda row: getattr(row, field), reverse=True)[:30]
                record[field] = [{"op": row.key, "calls": row.count, "us": getattr(row, field)}
                                 for row in largest if getattr(row, field) > 0]
        return record, actual

    def run(self, case, fixtures):
        begin = time.perf_counter()
        prefixes = []
        for source in case["prefixes"]:
            doc = fixtures[source["name"]]
            ids = doc["ids"][:case["context"]]
            if token_sha(ids) != source["token_sha256"] or (
                    token_sha(ids) != doc["token_sha256"][str(case["context"])]):
                raise RuntimeError("Open pilot prefix changed")
            prefixes.append(ids)
        if len(set(case_["name"] for case_ in case["prefixes"])) != len(prefixes):
            raise RuntimeError("Batch prefixes must be independent")
        if token_sha([token for seq in prefixes for token in seq]) != case["input_sha256"]:
            raise RuntimeError("Ordered pilot batch binding changed")
        warmup = 0
        if case["warmup"]:
            start = time.perf_counter()
            for prefix in prefixes:
                self.decode([prefix], 4)
            self.decode(prefixes, 4)
            warmup = time.perf_counter() - start
        results = []
        actual = {}
        order = case["order"]
        for arm in order:
            repeated = [prefixes] if arm == "batched" else [[prefix] for prefix in prefixes]
            tokens = []
            for group in repeated:
                row, generated = self.decode(
                    group, case["steps"], profile=case["profile"] and arm == "batched",
                    baseline=arm == "sequential",
                )
                results.append(row)
                tokens.extend(generated)
            if arm in actual and tokens != actual[arm]:
                raise RuntimeError("A repeated ABBA arm changed greedy output")
            actual[arm] = tokens
        matches = actual["batched"] == actual["sequential"]
        return {
            "stop": "pilot_cap" if case["pilot_cap"] else "fixed",
            "tokens": case["steps"] + 1, "token_match": matches, "warmup_s": warmup,
            "elapsed_s": time.perf_counter() - begin, "order": order, "metrics": results,
            "output_token_sha256": token_sha([i for seq in actual["batched"] for i in seq]),
            "output_ids": actual,
            "phase_budget": {
                "observed_decode_steps": case["steps"],
                "observed_decode_s": sum(row["decode_s"] for row in results),
                "measured_ttft_s": sum(row["ttft_s"] for row in results),
                "warmup_s": warmup,
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--binding", required=True, type=Path)
    parser.add_argument("--binding-sha256", required=True)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--fixtures-sha256", required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if not sys.flags.isolated or not sys.dont_write_bytecode or not all(
        p.resolve(strict=True).is_relative_to(root) for p in (Path.cwd(), args.inputs,
                                                            args.binding, args.fixtures)
    ):
        raise RuntimeError("A requires isolated XXII paths and -IB")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    bound(args.binding, args.binding_sha256)
    fixtures = json.loads(bound(args.fixtures, args.fixtures_sha256).read_bytes())
    with redirect_stdout(sys.stderr):
        model = load(args.inputs, Path("E:/MosaicXX").resolve(), Path("E:/MosaicXIX").resolve(),
                     "shared2001", lambda *args, **kwargs: None)
        sampler = GpuSamples()
        bench = Inference(model, sampler)
    publish({"event": "ready", "binding_sha256": args.binding_sha256})
    try:
        for line in sys.stdin:
            case = json.loads(line)
            with redirect_stdout(sys.stderr):
                row = bench.run(case, fixtures)
            publish({**row, "case_id": case["case_id"], "input_sha256": case["input_sha256"]})
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
