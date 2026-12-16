"""Conditional #7634 extension. Import only in a dedicated extra job process."""
import sys

import timed

EXTRA = ("dense_61", "shared_61", "shared_73", "dense_73", "shared_89", "dense_89")
if len(timed.JOBS) != 12 or timed.BUDGET != 48.0 or set(EXTRA).intersection(timed.JOBS):
    raise RuntimeError("Expected original 12-job timed.py")
for name in EXTRA:
    kind, seed = name.split("_")
    timed.JOBS[name] = (kind, int(seed))


if __name__ == "__main__":
    if sys.argv[1:] == ["--list"]:
        print(*EXTRA, sep="\n")
    else:
        import timed_job
        if len(sys.argv) != 2 or sys.argv[1] not in EXTRA or timed_job.timed is not timed:
            raise SystemExit("Expected one extra job ID")
        timed_job.main()
