"""Regenerate or verify the deterministic CB-LOWER-01 receipt."""

import argparse
import hashlib
import json
from pathlib import Path

from geometry import bounds, loop_witnesses
from interfaces import graph_results
from precision import sweep
from stagecraft import ORDERS, compare

HERE = Path(__file__).resolve().parent
RECEIPT = HERE / "results.json"
SOURCES = (
    "geometry.py",
    "interfaces.py",
    "precision.py",
    "stagecraft.py",
    "Lower.lean",
    "lean-toolchain",
    "replay.py",
    "test_lower.py",
)


def generate():
    return {
        "study": "CB-LOWER-01",
        "scope": "Exhaustive synthetic domains. Costs in declared abstract units per world.",
        "sources_sha256_lf": {
            name: hashlib.sha256(
                (HERE / name).read_text(encoding="utf-8").encode()
            ).hexdigest()
            for name in SOURCES
        },
        "bounds": list(bounds()),
        "loops": list(loop_witnesses()),
        "graph": graph_results(),
        "precision": sweep(),
        "deployments": {order: compare(order) for order in ORDERS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace results.json")
    args = parser.parse_args()
    data = generate()
    canonical = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if args.write:
        RECEIPT.write_text(canonical, encoding="utf-8", newline="\n")
    elif RECEIPT.read_text(encoding="utf-8") != canonical:
        raise SystemExit("receipt differs from replay")
    print("wrote" if args.write else "verified", RECEIPT.name)
    for order, result in data["deployments"].items():
        print(order, result["frontier"], "qualified", result["qualified"])


if __name__ == "__main__":
    main()
