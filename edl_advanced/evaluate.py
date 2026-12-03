"""Deterministic learned-policy evaluation with explicit seeds and interface checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .env import AdvancedEnv, ENVIRONMENT_VERSION, ROOT
from .environment_factory import CONTROLLERS, make_environment, controller_from_snapshot


def verify_run_sources(run):
    """Reject evaluation with changed observations, task logic or model assets."""
    hashes = json.loads((run / "source_sha256.json").read_text(encoding="utf-8"))
    hashes = {relative.replace("\\", "/"): expected for relative, expected in hashes.items()}
    snapshot = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    controller = controller_from_snapshot(snapshot)
    required = {f"edl_advanced/{name}.py" for name in ("env", "observation", "reward", "task")}
    factory = "edl_advanced/environment_factory.py"
    if controller == "bounded":
        required.update((factory, "edl_advanced/control_candidate.py"))
    elif factory in hashes:
        required.add(factory)
    for relative in sorted(required):
        if relative not in hashes:
            raise ValueError(f"Missing training source hash: {relative}")
        expected = hashes[relative]
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Training source differs: {relative}; use the run's source snapshot")
    model_hash_file = run / "model_sha256.json"
    if model_hash_file.exists():
        assets = json.loads(model_hash_file.read_text(encoding="utf-8"))
    else:
        manifest = json.loads((run / "model_source_manifest.json").read_text(encoding="utf-8"))
        assets = {f"starter/week12/{row['path']}": row["sha256"] for row in manifest["files"] if row["path"].startswith("models/")}
    for relative, expected in assets.items():
        relative = relative.replace("\\", "/")
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Training model asset differs: {relative}")


def check_policy_interface(model, environment):
    if getattr(model, "environment_version", None) != ENVIRONMENT_VERSION:
        raise ValueError("Policy environment version mismatch")
    if getattr(model, "interface_signature", None) != environment.interface_signature:
        raise ValueError("Policy observation/action/control signature mismatch")
    if model.observation_space.shape != environment.observation_space.shape or model.action_space.shape != environment.action_space.shape:
        raise ValueError("Policy spaces mismatch")


def evaluate_model(model, environment, seeds):
    check_policy_interface(model, environment)
    rows = []
    for seed in seeds:
        obs, initial = environment.reset(seed=int(seed))
        total = 0.; steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = environment.step(action)
            total += reward; steps += 1
        rows.append({
            "seed": int(seed), "initial_cube_pose": initial["initial_cube_pose"],
            "success": info["is_success"], "termination_reason": info["termination_reason"],
            "elapsed_s": info["elapsed_s"], "steps": steps, "episode_return": float(total),
            "grasped": info["grasped"], "lifted": info["lifted"],
            "hold_elapsed_s": info["hold_elapsed_s"], "final_cube_xyz": info["cube_xyz"],
            "final_goal_distance_m": float(np.linalg.norm(np.array(info["cube_xyz"][:2]) - [.39, 0.])),
        })
    return {
        "rl_policy_used": True, "simulation_state_observation": True,
        "episodes": len(rows), "successes": sum(row["success"] for row in rows),
        "success_rate": sum(row["success"] for row in rows) / len(rows),
        "mean_final_goal_distance_m": float(np.mean([row["final_goal_distance_m"] for row in rows])),
        "trials": rows,
    }


def main():
    import torch
    from stable_baselines3 import SAC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--model", choices=("final", "best"), default="final")
    parser.add_argument("--controller", choices=CONTROLLERS, help="Optional assertion; evaluation always reconstructs the run's saved controller")
    parser.add_argument("--policy", type=Path, help="Explicit trusted checkpoint ZIP from this run")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=20000)
    parser.add_argument("--final", action="store_true", help="Final policy evaluation: exactly seeds 0..9")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error("episodes must be 1..100")
    if args.seed_start < 10 and not args.final:
        parser.error("Use validation seeds >=10, or explicit --final for seeds 0..9")
    snapshot = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    controller = controller_from_snapshot(snapshot)
    if args.controller is not None and args.controller != controller:
        parser.error("Requested controller does not match the saved run")
    verify_run_sources(args.run_dir)
    if args.final and snapshot["effective"]["smoke"]:
        parser.error("A smoke-test model cannot be used for final submission evaluation")
    seeds = list(range(10)) if args.final else list(range(args.seed_start, args.seed_start + args.episodes))
    output = args.output or args.run_dir / ("evaluation_final.json" if args.final else f"evaluation_{args.seed_start}.json")
    policy_path = args.policy or args.run_dir / f"policy_{args.model}.zip"
    if args.policy and not args.output and not args.final:
        output = args.run_dir / "checkpoint_evaluations" / f"{policy_path.stem}_seed{args.seed_start}.json"
    if not policy_path.is_file():
        parser.error(f"Policy does not exist: {policy_path}")
    if output.exists():
        parser.error("Output already exists; choose a new --output to preserve prior results")
    torch.set_num_threads(1)
    env = make_environment(controller, config=snapshot["config"], reward_variant=snapshot["effective"]["reward_variant"])
    try:
        if snapshot["interface_signature"] != env.interface_signature:
            raise ValueError("Saved run interface signature differs from the reconstructed environment")
        model = SAC.load(str(policy_path), device="cpu")
        result = evaluate_model(model, env, seeds)
        result["model_timesteps"] = int(model.num_timesteps)
        result["gradient_updates"] = int(model._n_updates)
        result["run_directory"] = str(args.run_dir.resolve())
        result["policy_file"] = str(policy_path)
        result["policy_sha256"] = hashlib.sha256(policy_path.read_bytes()).hexdigest()
        result["environment_version"] = ENVIRONMENT_VERSION
        result["controller"] = controller
        result["interface_signature"] = env.interface_signature
        result["evaluator_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        result["smoke_model"] = snapshot["effective"]["smoke"]
        result["final_seed_evaluation"] = args.final
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Learned-policy evaluation: {result['successes']}/{result['episodes']}; {output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
