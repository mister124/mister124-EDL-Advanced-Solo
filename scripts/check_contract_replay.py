"""Replay complete JSON snapshots without ROS, motor I/O, or physics stepping."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edl_advanced.contract_replay import ContractReplay, simulation_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSON record; schema is described in docs/practice/contract_replay.md")
    source.add_argument("--demo", action="store_true", help="Synthetic simulator input; not hardware evidence")
    parser.add_argument("--candidate-ik", action="store_true", help="Opt-in bounded IK command preview; not baseline policy compatibility")
    parser.add_argument("--max-age-s", type=float, default=.25)
    parser.add_argument("--output", type=Path, help="Optional new JSON report; existing paths are never overwritten")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Output exists; choose a new path")
    replay = None
    try:
        snapshot = simulation_snapshot() if args.demo else json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(snapshot, dict):
            raise ValueError("input must be a JSON object")
        replay = ContractReplay(max_age_s=args.max_age_s)
        result = replay.inspect(snapshot, candidate_ik=args.candidate_ik)
        encoded = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(encoded + "\n")
        print(encoded)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    finally:
        if replay is not None:
            replay.close()


if __name__ == "__main__":
    main()
