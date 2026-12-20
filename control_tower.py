"""Command-line entry point for semester project routing."""

import argparse
from dataclasses import asdict
import json

from src.control_tower.routing import Router
from src.evaluation.stamping import output_label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", nargs=2, type=int, required=True, metavar=("ROW", "COL"))
    parser.add_argument("--goal", nargs=2, type=int, action="append", required=True,
                        metavar=("ROW", "COL"))
    parser.add_argument("--algorithm", choices=("astar", "ucs"), default="astar")
    parser.add_argument("--fragile-destination", nargs=2, type=int, metavar=("ROW", "COL"))
    args = parser.parse_args()
    label = output_label(False)
    result = Router().plan(args.start, args.goal, algorithm=args.algorithm,
                           fragile_destination=args.fragile_destination)
    print(json.dumps({"stamp": label, "algorithm": args.algorithm,
                      "replay_verified": result.status == "solved",
                      "result": asdict(result)}, indent=2))
    return 0 if result.status == "solved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
