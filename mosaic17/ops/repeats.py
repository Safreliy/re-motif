"""Independent 21-block precision and latency checks of the original graph contrast."""
from closeout import measurement
import json

rows = []
for batch in (16, 1):
    for suffix, flags, seconds in [
        ("", "--modes train --precisions bf16", 170),
        ("fp32", "--modes train --precisions fp32", 300),
        ("kv", "--modes prefill decode", 300),
    ]:
        name = f"repeat{batch}{suffix}"
        rows.append(measurement(name, f"bench --out runs/{name}.jsonl --batches {batch} "
                                f"--pairs 0 {flags} --blocks 21 --seconds {seconds}"))

rows.append(measurement("repeatfusion", "bench.extra --out runs/repeatfusion.jsonl "
                        "--batches 16 --modes train --precisions bf16 --pairs 0 --blocks 21 --seconds 110"))

rows.append(measurement("repeatfusion1", "bench.extra --out runs/repeatfusion1.jsonl "
                        "--batches 1 --modes train --precisions bf16 --blocks 21 --seconds 40"))

if __name__ == "__main__":
    print(json.dumps(rows, indent=2))
