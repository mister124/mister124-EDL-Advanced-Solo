"""Trace trusted saved policies without changing training or environment sources.

Diagnostics use private environment state for inspection only. These signals
are never supplied to the policy. Output is created exclusively, never replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from edl_advanced.environment_factory import make_environment, controller_from_snapshot
from edl_advanced.evaluate import check_policy_interface, verify_run_sources


def environment_for_trace(snapshot):
    """Trace exactly the saved controller; never reinterpret bounded as default."""
    env = make_environment(controller_from_snapshot(snapshot), config=snapshot["config"],
                           reward_variant=snapshot["effective"]["reward_variant"])
    if snapshot["interface_signature"] != env.interface_signature:
        env.close()
        raise ValueError("Saved run interface differs from the diagnostic environment")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=("final", "best"), default="final")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=20010)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 20 or args.seed_start < 10:
        parser.error("Use 1..20 episodes and validation seeds >=10")
    if args.output.exists():
        parser.error("Output already exists; select a new output path")

    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)
    verify_run_sources(args.run_dir)
    snapshot = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    policy = args.run_dir / f"policy_{args.model}.zip"
    model = SAC.load(str(policy), device="cpu")
    env = environment_for_trace(snapshot)
    try:
        check_policy_interface(model, env)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for seed in range(args.seed_start, args.seed_start + args.episodes):
                obs, initial = env.reset(seed=seed)
                initial_state = env._state()
                rows = []
                done = False
                print(f"TRACE seed={seed}", flush=True)
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    state = env._state()
                    rows.append({
                        "step": len(rows) + 1, "time_s": state["time_s"],
                        "eef_xyz_m": state["eef_xyz"].tolist(),
                        "cube_xyz_m": state["cube_xyz"].tolist(),
                        "reach_distance_m": float(np.linalg.norm(state["eef_xyz"] - state["cube_xyz"])),
                        "gripper_angle_rad": float(state["joint_positions"][-1]),
                        "gripper_target_rad": float(env.data.ctrl[env.actuators[-1]]),
                        "action": action.tolist(), "ik_rejected": bool(info["ik_rejected"]),
                        "both_jaws_loaded": bool(state["both_jaws_loaded"]),
                        "unsafe_collision": bool(state["unsafe_collision"]),
                        "grasped": bool(info["grasped"]), "lifted": bool(info["lifted"]),
                        "reward": float(reward), "reward_terms": info["reward_terms"],
                    })
                    done = terminated or truncated
                actions = np.asarray([r["action"] for r in rows])
                eef = np.asarray([r["eef_xyz_m"] for r in rows])
                summary = {
                    "seed": seed, "initial_cube_pose": initial["initial_cube_pose"],
                    "steps": len(rows), "success": bool(info["is_success"]),
                    "termination_reason": info["termination_reason"],
                    "grasped": bool(info["grasped"]), "lifted": bool(info["lifted"]),
                    "initial_reach_m": float(np.linalg.norm(initial_state["eef_xyz"] - initial_state["cube_xyz"])),
                    "minimum_reach_m": min(r["reach_distance_m"] for r in rows),
                    "final_reach_m": rows[-1]["reach_distance_m"],
                    "ik_rejection_fraction": float(np.mean([r["ik_rejected"] for r in rows])),
                    "both_jaws_loaded_steps": sum(r["both_jaws_loaded"] for r in rows),
                    "unsafe_collision_steps": sum(r["unsafe_collision"] for r in rows),
                    "mean_action": actions.mean(axis=0).tolist(),
                    "eef_min_m": eef.min(axis=0).tolist(), "eef_max_m": eef.max(axis=0).tolist(),
                    "gripper_angle_min_rad": min(r["gripper_angle_rad"] for r in rows),
                    "gripper_angle_max_rad": max(r["gripper_angle_rad"] for r in rows),
                }
                record = {
                    "diagnostic_only": True, "rl_policy_used": True,
                    "run_directory": str(args.run_dir.resolve()),
                    "policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
                    "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "interface_signature": env.interface_signature,
                    "controller": controller_from_snapshot(snapshot),
                    "summary": summary, "steps": rows,
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps(summary), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
