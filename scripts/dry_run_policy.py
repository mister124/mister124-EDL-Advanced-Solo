"""Replay a complete external snapshot through a saved bounded policy, without I/O to motors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from edl_advanced.contract_replay import ContractReplay, simulation_snapshot
from edl_advanced.environment_factory import controller_from_snapshot, make_environment
from edl_advanced.evaluate import check_policy_interface, verify_run_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--model", choices=("final", "best"), default="final")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Complete base_link JSON snapshot")
    source.add_argument("--demo", action="store_true", help="Synthetic simulator fixture only")
    parser.add_argument("--max-age-s", type=float, default=.25)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")

    from stable_baselines3 import SAC
    import torch

    torch.set_num_threads(1)
    snapshot = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    controller = controller_from_snapshot(snapshot)
    if controller != "bounded":
        parser.error("This dry run requires a saved bounded controller")
    verify_run_sources(args.run_dir)
    policy_path = args.run_dir / f"policy_{args.model}.zip"
    if not policy_path.is_file():
        parser.error(f"Policy does not exist: {policy_path}")
    policy = SAC.load(str(policy_path), device="cpu")
    environment = make_environment(controller, config=snapshot["config"],
                                   reward_variant=snapshot["effective"]["reward_variant"])
    replay = None
    try:
        if snapshot["interface_signature"] != environment.interface_signature:
            raise ValueError("Saved run interface differs from reconstructed environment")
        check_policy_interface(policy, environment)
        record = simulation_snapshot() if args.demo else json.loads(args.input.read_text(encoding="utf-8-sig"))
        if not isinstance(record, dict):
            raise ValueError("Input must be one JSON object")
        record = dict(record)
        record["action"] = [0.] * 6
        replay = ContractReplay(max_age_s=args.max_age_s)
        observation = replay.inspect(record)["observation"]
        action, _ = policy.predict(np.asarray(observation, dtype=np.float32), deterministic=True)
        record["action"] = np.asarray(action).tolist()
        inspected = replay.inspect(record, candidate_ik=True)
        if inspected["candidate_ik"]["interface_signature"] != environment.interface_signature:
            raise ValueError("Bounded IK preview signature differs from saved policy")
        result = {
            "motor_commands_sent": False,
            "hardware_verified": False,
            "policy_used": True,
            "synthetic_demo": bool(args.demo),
            "policy_path": str(policy_path),
            "policy_sha256": hashlib.sha256(policy_path.read_bytes()).hexdigest(),
            "controller": controller,
            "interface_signature": environment.interface_signature,
            "deterministic_action": record["action"],
            "replay": inspected,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        print(f"Policy dry run saved: {args.output}; motor_commands_sent=false")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    finally:
        if replay is not None:
            replay.close()
        environment.close()


if __name__ == "__main__":
    main()
