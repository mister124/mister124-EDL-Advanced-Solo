"""20 Hz scripted wrist/transport comparisons; no policy or default changes.

Compare identical normalized action sequences and include a matched physical
wrist-request control. Different wrist limits imply different rotation speeds;
this experiment is not a policy success-rate or equal-speed task comparison.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edl_advanced.env import AdvancedEnv, load_config
from edl_advanced.control_candidate import BoundedControlCandidate
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady, fk_position


class PhysicsObserver:
    """Observe each physics step without changing dynamics or task decisions."""

    def _observe_task(self, state):
        super()._observe_task(state)
        if getattr(self, "record_physics", False):
            self.contact_lost |= not state["both_jaws_loaded"]
            self.unsafe_seen |= state["unsafe_collision"]
            self.floor_seen |= state["floor_contact"]
            self.minimum_clearance = min(self.minimum_clearance, state["clearance_m"])


class ObservedV2(PhysicsObserver, AdvancedEnv):
    pass


class ObservedBounded(PhysicsObserver, BoundedControlCandidate):
    pass


def sequence(program, grip, wrist_limit):
    actions = np.zeros((20, 6), dtype=np.float32)
    actions[:, -1] = grip
    pulse = np.r_[np.ones(5), -np.ones(5), np.zeros(10)]
    if program in ("flex_pulse", "transport_flex", "matched_flex"):
        actions[:, 3] = pulse * (.05 / wrist_limit if program == "matched_flex" else 1.)
    if program == "roll_pulse":
        actions[:, 4] = pulse
    if program == "transport_flex":
        actions[:, 0] = .25
        actions[:, 1] = -.125
    return actions


def rollout(env, snapshot, program):
    env.record_physics = False
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    # Restore the monitor's relevant history for this partial diagnostic replay.
    env.monitor.grasped = bool(before["both_jaws_loaded"])
    env.monitor.lifted = bool(before["both_jaws_loaded"] and before["clearance_m"] >= .01
                              and not before["floor_contact"])
    lo, hi = env.control["gripper_range_rad"]
    grip = np.clip(2 * (before["joint_positions"][-1] - lo) / (hi - lo) - 1, -1, 1)
    actions = sequence(program, grip, env.control["wrist_scale_rad"][0])
    env.contact_lost = env.unsafe_seen = env.floor_seen = False
    env.minimum_clearance = before["clearance_m"]
    env.record_physics = True
    started = env.data.time
    reference = before["eef_xyz"].copy()
    initial_cube = before["cube_xyz"].copy()
    samples = []
    for action in actions:
        # A fixed world reference integrates the full requested Cartesian path;
        # local command accuracy alone can hide drift when targets reanchor.
        reference = np.clip(reference + action[:3] * env.control["position_scale_m"],
                            env.control["eef_low_m"], env.control["eef_high_m"])
        command = env._command(action)
        command_fk = fk_position(env, command)
        rejected = bool(env.ik_rejected)
        obs, reward, terminated, truncated, info = env.step(action)
        after = env._state()
        if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
            raise RuntimeError("Nonfinite observation or reward")
        samples.append({
            "elapsed_s": float(env.data.time - started),
            "action": action.tolist(),
            "tracking_error_m": float(np.linalg.norm(after["eef_xyz"] - command_fk)),
            "world_reference_error_m": float(np.linalg.norm(after["eef_xyz"] - reference)),
            "world_reference_xyz_m": reference.tolist(),
            "eef_xyz_m": after["eef_xyz"].tolist(),
            "cube_xyz_m": after["cube_xyz"].tolist(),
            "wrist_positions_rad": after["joint_positions"][3:5].tolist(),
            "both_jaws_loaded": bool(after["both_jaws_loaded"]),
            "ik_rejected": rejected,
            "termination_reason": info["termination_reason"],
        })
        if terminated or truncated:
            break
    env.record_physics = False
    return {
        "program": program, "requested_steps": len(actions), "completed_steps": len(samples),
        "initial_loaded": bool(before["both_jaws_loaded"]),
        "initial_clearance_m": before["clearance_m"],
        "contact_lost": bool(env.contact_lost), "floor_contact_seen": bool(env.floor_seen),
        "unsafe_collision_seen": bool(env.unsafe_seen),
        "minimum_clearance_m": env.minimum_clearance,
        "max_tracking_error_m": max(s["tracking_error_m"] for s in samples),
        "max_world_reference_error_m": max(s["world_reference_error_m"] for s in samples),
        "final_world_reference_error_m": samples[-1]["world_reference_error_m"],
        "cube_displacement_m": (np.asarray(samples[-1]["cube_xyz_m"]) - initial_cube).tolist(),
        "ik_rejections": sum(s["ik_rejected"] for s in samples),
        "termination_reason": samples[-1]["termination_reason"], "samples": samples,
    }


def inspect():
    config = load_config()
    envs = {}
    for name, cls in (("v2", ObservedV2), ("bounded", ObservedBounded)):
        for limit in (.10, .05):
            settings = copy.deepcopy(config)
            settings["control"]["wrist_scale_rad"] = [limit, limit]
            envs[f"{name}_wrist_{limit:.2f}"] = cls(config=settings)
    rows, preparations = [], []
    try:
        for pose_index, pose in enumerate(([.3, 0., 0.], [.32, .045, -.7])):
            diagnostic = WristSnapshots(*pose, next(iter(envs.values())).model)
            error = None
            try:
                diagnostic.run_pick_place(*pose)
            except SnapshotReady:
                pass
            except (RuntimeError, ValueError) as exc:
                error = str(exc)
            snapshots = [(name, data) for name, data in diagnostic.snapshots
                         if name in ("hold_lift", "transport_4")]
            preparations.append({"pose": pose, "error": error,
                                 "captured_stages": [name for name, _ in snapshots]})
            for stage, snapshot in snapshots:
                for label, env in envs.items():
                    for program in ("hold", "flex_pulse", "roll_pulse", "transport_flex", "matched_flex"):
                        row = rollout(env, snapshot, program)
                        row.update(controller=label, pose_index=pose_index, stage=stage)
                        rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; preparation error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Partial snapshot replays, 20 normal env steps at 20Hz; no full task success evaluation",
            "comparison": "Same normalized inputs except matched_flex uses equal physical wrist requests; smaller limits change rotation speed",
            "monitor_history": "Grasp/lift flags reconstructed from snapshot contacts and clearance; full original monitor history is not restored",
            "physics_observation": "Contact/floor/unsafe/clearance monitored at every env physics step",
            "physics_parameters_changed": False, "preparation": preparations,
            "interface_signatures": {name: env.interface_signature for name, env in envs.items()},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_wrist_rollout.py", "scripts/check_wrist_tracking.py",
                                           "scripts/check_control_sweep.py", "scripts/test_pick_place.py",
                                           "scripts/test_grasp.py", "edl_advanced/env.py",
                                           "edl_advanced/control_candidate.py", "configs/advanced.json"]},
            "mujoco_version": mujoco.__version__, "rows": rows,
        }
    finally:
        for env in envs.values():
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    report = inspect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Completed {len(report['rows'])} rollouts; {args.output}")


if __name__ == "__main__":
    main()
