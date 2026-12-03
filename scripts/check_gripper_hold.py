"""Compare 0.08/0.00 rad grip targets with identical fixed arm targets.

Scripted physical snapshot diagnostics only; no policy, model physics, or
default environment changes. Contact forces are observed each physics step.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_hold_drift import HoldV2, HoldBounded
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady


class ForceObserver:
    def _observe_task(self, state):
        super()._observe_task(state)
        if getattr(self, "record_forces", False):
            self.force_trace.append({
                "elapsed_s": float(state["time_s"] - self.grip_started),
                "fixed_jaw_force_n": state["fixed_jaw_force_n"],
                "moving_jaw_force_n": state["moving_jaw_force_n"],
                "both_jaws_loaded": bool(state["both_jaws_loaded"]),
                "floor_contact": bool(state["floor_contact"]),
                "unsafe_collision": bool(state["unsafe_collision"]),
                "clearance_m": state["clearance_m"],
            })


class GripV2(ForceObserver, HoldV2):
    pass


class GripBounded(ForceObserver, HoldBounded):
    pass


def relative_cube(env, state):
    return env.data.site_xmat[env.eef].reshape(3, 3).T @ (state["cube_xyz"] - state["eef_xyz"])


def replay_grip(env, snapshot, grip_rad, steps=60):
    low, high = env.control["gripper_range_rad"]
    if not np.isfinite(grip_rad) or not low <= grip_rad <= high:
        raise ValueError("Gripper target must be finite and within configured limits")
    env.record_physics = env.record_forces = False
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    env.monitor.grasped = bool(before["both_jaws_loaded"])
    env.monitor.lifted = bool(before["both_jaws_loaded"] and before["clearance_m"] >= .01
                              and not before["floor_contact"])
    env.diagnostic_hold_mode = "previous_target"
    env.diagnostic_hold_target = env.data.ctrl[env.actuators].copy()
    action = np.zeros(6, dtype=np.float32)
    action[-1] = 2 * (grip_rad - low) / (high - low) - 1
    env.grip_started = env.data.time
    env.force_trace = []
    env.record_forces = True
    initial_relative = relative_cube(env, before)
    samples = []
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(action)
        after = env._state()
        if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
            raise RuntimeError("Nonfinite diagnostic observation or reward")
        samples.append({
            "elapsed_s": float(env.data.time - env.grip_started),
            "cube_displacement_m": (after["cube_xyz"] - before["cube_xyz"]).tolist(),
            "cube_drift_m": float(np.linalg.norm(after["cube_xyz"] - before["cube_xyz"])),
            "cube_relative_displacement_m": float(np.linalg.norm(relative_cube(env, after) - initial_relative)),
            "eef_drift_m": float(np.linalg.norm(after["eef_xyz"] - before["eef_xyz"])),
            "actual_gripper_rad": float(after["joint_positions"][-1]),
            "gripper_target_rad": float(env.data.ctrl[env.actuators[-1]]),
            "arm_target_rad": env.data.ctrl[env.actuators[:5]].tolist(),
            "both_jaws_loaded": bool(after["both_jaws_loaded"]),
            "termination_reason": info["termination_reason"],
        })
        if terminated or truncated:
            break
    env.record_forces = False
    steady = [r for r in env.force_trace if r["elapsed_s"] >= .25 - 1e-9]
    return {
        "requested_gripper_rad": grip_rad, "requested_steps": steps,
        "completed_steps": len(samples), "initial_loaded": bool(before["both_jaws_loaded"]),
        "initial_arm_target_rad": snapshot.ctrl[env.actuators[:5]].tolist(),
        "contact_lost": any(not r["both_jaws_loaded"] for r in env.force_trace),
        "floor_contact_seen": any(r["floor_contact"] for r in env.force_trace),
        "unsafe_collision_seen": any(r["unsafe_collision"] for r in env.force_trace),
        "max_eef_drift_m": max(r["eef_drift_m"] for r in samples),
        "max_cube_drift_m": max(r["cube_drift_m"] for r in samples),
        "max_relative_cube_displacement_m": max(r["cube_relative_displacement_m"] for r in samples),
        "minimum_clearance_m": min(r["clearance_m"] for r in env.force_trace),
        "mean_fixed_force_after_025s_n": (float(np.mean([r["fixed_jaw_force_n"] for r in steady])) if steady else None),
        "mean_moving_force_after_025s_n": (float(np.mean([r["moving_jaw_force_n"] for r in steady])) if steady else None),
        "peak_fixed_force_n": max(r["fixed_jaw_force_n"] for r in env.force_trace),
        "peak_moving_force_n": max(r["moving_jaw_force_n"] for r in env.force_trace),
        "termination_reason": samples[-1]["termination_reason"],
        "interface_signature": env.interface_signature,
        "samples": samples, "physics_force_trace": env.force_trace,
    }


def inspect():
    envs = {"v2": GripV2(), "bounded": GripBounded()}
    preparation, rows = [], []
    try:
        for pose_index, pose in enumerate(([.3, 0., 0.], [.32, .045, -.7])):
            diagnostic = WristSnapshots(*pose, envs["v2"].model)
            error = None
            try:
                diagnostic.run_pick_place(*pose)
            except SnapshotReady:
                pass
            except (RuntimeError, ValueError) as exc:
                error = str(exc)
            snapshots = [(name, data) for name, data in diagnostic.snapshots
                         if name in ("hold_lift", "transport_4")]
            preparation.append({"pose": pose, "error": error,
                                "captured_stages": [name for name, _ in snapshots]})
            for stage, snapshot in snapshots:
                for label, env in envs.items():
                    for grip in (.08, .00):
                        row = replay_grip(env, snapshot, grip)
                        row.update(controller=label, pose_index=pose_index, stage=stage)
                        rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Fixed original arm/wrist targets, 3s grip comparison from two lifted and two transport snapshots; no full task evaluation",
            "physics_parameters_changed": False,
            "force_summary": "Normal jaw forces averaged from 0.25s to actual termination; durations differ for failed trials",
            "relative_displacement": "Cube displacement in EEF site coordinates; includes repositioning during closure, not exclusively slip",
            "monitor_history": "Grasp/lift flags reconstructed from start contact/clearance, not complete task history",
            "preparation": preparation, "rows": rows, "mujoco_version": mujoco.__version__,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_gripper_hold.py", "scripts/check_hold_drift.py",
                                           "scripts/check_wrist_rollout.py", "scripts/check_wrist_tracking.py",
                                           "scripts/check_control_sweep.py", "scripts/test_pick_place.py",
                                           "scripts/test_grasp.py", "edl_advanced/env.py",
                                           "edl_advanced/control_candidate.py", "configs/advanced.json"]},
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
    print(f"Completed {len(report['rows'])} gripper comparisons; {args.output}")


if __name__ == "__main__":
    main()
