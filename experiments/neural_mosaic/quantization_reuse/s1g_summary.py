"""Check the S1G synthetic scores and summarize paired wins, using only the stdlib."""
import hashlib
import json
from pathlib import Path
from statistics import mean


def main():
    root = Path(__file__).resolve().parent
    data = json.loads((root / "s1g_scores.json").read_text(encoding="utf-8"))
    source = (root / "s1g_probe.py").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != data["sha256"]:
        raise ValueError("The synthetic generator differs from the measured version")
    scores = {}
    for rho, seed, private, shared in data["rows"]:
        cell = scores.setdefault(rho, {})
        if seed in cell or not (0 <= rho <= 1 and 0 < private < 1 and 0 < shared < 1):
            raise ValueError("Invalid scores or duplicate pair")
        cell[seed] = private, shared
    if len(scores) != 12 or any(set(c) != set(range(801, 817)) for c in scores.values()):
        raise ValueError("Expected 12 levels x 16 paired runs")
    print("rho     private   shared   shared wins")
    for rho, cell in sorted(scores.items()):
        a, b = zip(*cell.values())
        wins = sum(y > x for x, y in cell.values())
        print(f"{rho:5.3f}   {mean(a):7.3%}   {mean(b):7.3%}   {wins:2d}/16")


if __name__ == "__main__":
    main()
