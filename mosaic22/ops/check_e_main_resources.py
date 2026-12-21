"""Verify experiment startup resources after the previous chain exits."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re

from host_snapshot import snapshot
from inventory import ssh_ps
from smoke_transport import HEADER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last-chain", required=True)
    parser.add_argument("--phase", choices=("e-main", "q-main", "b02-micro"), default="e-main")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"Open-CHAIN-[0-9]{2}", args.last_chain):
        raise ValueError("Invalid prior chain ID")
    if args.phase in {"e-main", "b02-micro"} and args.archive is None:
        raise ValueError("This preflight must include the exact accepted package size")
    prior = snapshot(args.last_chain)
    if (prior["chain"]["status"] not in {"finished", "stopped"} or prior["chain"]["current"] is not None
            or prior["live"] or prior["lock"] != "readable_exclusive_at_probe"):
        raise RuntimeError("The preceding GPU work has not released its processes and lock")
    reply = ssh_ps(HEADER + r'''
$memory=Get-CimInstance Win32_OperatingSystem
$volume=Get-Volume -DriveLetter E
$gpu=& nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits
[pscustomobject]@{
 utc=[DateTime]::UtcNow.ToString('o');ram_available_bytes=[int64]$memory.FreePhysicalMemory*1024;
 ram_total_bytes=[int64]$memory.TotalVisibleMemorySize*1024;disk_E_free_bytes=[int64]$volume.SizeRemaining;
 volume_label=$volume.FileSystemLabel;gpu_mib=$gpu;root_reparse=$false
} | ConvertTo-Json -Compress
''', 30)
    report = json.loads(reply)
    report["gpu_free_bytes"] = int(report["gpu_mib"].split(",")[0]) * 2**20
    if args.phase == "e-main":
        floors = {"vram": 14801698816, "disk_E": 12 * 2**30 + 10 * args.archive.stat().st_size,
                  "host_ram": 2**31}
        budget = {"E_main_budget_s": 7200}
    elif args.phase == "q-main":
        # Maximum reserved across the 18 open generation and 18 open reference NLL cases.
        floors = {"vram": 14642315264, "disk_E": 12 * 2**30, "host_ram": 2**31}
        budget = {"Q_generation_budget_s": 8400, "Q_reference_nll_budget_s": 3600}
    else:
        floors = {"vram": 14870904832, "disk_E": 12 * 2**30 + 10 * args.archive.stat().st_size,
                  "host_ram": 2**31}
        budget = {"B02_micro_budget_s": 330}
    remaining = (datetime.fromisoformat("2026-12-22T09:44:19+00:00") -
                 datetime.fromisoformat(report["utc"])).total_seconds()
    passed = (report["gpu_free_bytes"] >= floors["vram"] and report["disk_E_free_bytes"] >= floors["disk_E"]
              and report["ram_available_bytes"] >= floors["host_ram"] and remaining >= sum(budget.values()))
    report.update(last_chain=args.last_chain, lock=prior["lock"], own_processes=prior["live"],
                  floors_bytes=floors, remaining_s=remaining, **budget, **{"pass": passed})
    result = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    args.out.write_text(result, encoding="utf-8")
    print(result, end="")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
