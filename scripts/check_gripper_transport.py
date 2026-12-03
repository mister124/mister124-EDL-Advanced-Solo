"""Grip closure comparison during scripted Cartesian transport (not RL).

0.25s close with original arm targets, 1s movement using normal IK control,
then 1.75s fixed final-arm-target hold. No source dynamics or defaults change.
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

from scripts.check_gripper_hold import ForceObserver, relative_cube
from scripts.check_wrist_rollout import ObservedV2, ObservedBounded
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady, fk_position


class TransportPhases:
    fixed_arm_target = None

    def interface_spec(self):
        spec = super().interface_spec()
        spec["diagnostic_transport"] = "close_fixed_move_ik_hold_fixed_v1"
        return spec

    def _command(self, action):
        if self.fixed_arm_target is None:
            return super()._command(action)
        if np.any(np.asarray(action)[:5] != 0):
            raise ValueError("Fixed-arm phases require zero arm/wrist action")
        lo, hi = self.control["gripper_range_rad"]
        grip = lo + (action[-1] + 1.) * .5 * (hi - lo)
        self.ik_rejected, self.last_ik_error = False, 0.
        return np.clip(np.r_[self.fixed_arm_target, grip], self.bounds[:, 0], self.bounds[:, 1])


class TransportV2(TransportPhases, ForceObserver, ObservedV2):
    pass


class TransportBounded(TransportPhases, ForceObserver, ObservedBounded):
    pass


def replay_transport(env, snapshot, grip, wrist=False, steps=60):
    lo, hi = env.control["gripper_range_rad"]
    if not np.isfinite(grip) or not lo <= grip <= hi:
        raise ValueError("Invalid gripper target")
    env.record_physics = env.record_forces = False
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    env.monitor.grasped = bool(before["both_jaws_loaded"])
    env.monitor.lifted = bool(before["both_jaws_loaded"] and before["clearance_m"] >= .01
                              and not before["floor_contact"])
    env.contact_lost = env.floor_seen = env.unsafe_seen = False
    env.minimum_clearance = before["clearance_m"]
    env.force_trace = []
    env.grip_started = env.data.time
    env.record_physics = env.record_forces = True
    reference = before["eef_xyz"].copy()
    initial_relative = relative_cube(env, before)
    samples = []
    for index in range(steps):
        action = np.zeros(6, dtype=np.float32)
        action[-1] = 2 * (grip - lo) / (hi - lo) - 1
        phase = "close" if index < 5 else "move" if index < 25 else "hold"
        if index == 0 or index == 25:
            env.fixed_arm_target = env.data.ctrl[env.actuators[:5]].copy()
        if phase == "move":
            env.fixed_arm_target = None
            action[0], action[1] = .25, -.125
            if wrist and index < 15:
                action[3] = .5 if index < 10 else -.5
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
            "phase": phase, "elapsed_s": float(env.data.time - env.grip_started),
            "action": action.tolist(), "arm_target_rad": env.data.ctrl[env.actuators[:5]].tolist(),
            "gripper_target_rad": float(env.data.ctrl[env.actuators[-1]]),
            "tracking_error_m": float(np.linalg.norm(after["eef_xyz"] - command_fk)),
            "world_reference_error_m": float(np.linalg.norm(after["eef_xyz"] - reference)),
            "world_reference_xyz_m": reference.tolist(), "eef_xyz_m": after["eef_xyz"].tolist(),
            "cube_xyz_m": after["cube_xyz"].tolist(),
            "relative_cube_displacement_m": float(np.linalg.norm(relative_cube(env, after) - initial_relative)),
            "both_jaws_loaded": bool(after["both_jaws_loaded"]), "ik_rejected": rejected,
            "termination_reason": info["termination_reason"],
        })
        if terminated or truncated:
            break
    env.record_physics = env.record_forces = False
    return {
        "requested_gripper_rad": grip, "wrist_pulse": wrist,
        "requested_steps": steps, "completed_steps": len(samples),
        "initial_loaded": bool(before["both_jaws_loaded"]),
        "contact_lost": bool(env.contact_lost), "floor_contact_seen": bool(env.floor_seen),
        "unsafe_collision_seen": bool(env.unsafe_seen), "minimum_clearance_m": env.minimum_clearance,
        "max_tracking_error_m": max(r["tracking_error_m"] for r in samples),
        "max_world_reference_error_m": max(r["world_reference_error_m"] for r in samples),
        "final_world_reference_error_m": samples[-1]["world_reference_error_m"],
        "max_relative_cube_displacement_m": max(r["relative_cube_displacement_m"] for r in samples),
        "cube_displacement_m": (np.array(samples[-1]["cube_xyz_m"]) - before["cube_xyz"]).tolist(),
        "eef_displacement_m": (np.array(samples[-1]["eef_xyz_m"]) - before["eef_xyz"]).tolist(),
        "ik_rejections": sum(r["ik_rejected"] for r in samples),
        "termination_reason": samples[-1]["termination_reason"],
        "samples": samples, "physics_force_trace": env.force_trace,
    }


def inspect():
    envs = {"v2": TransportV2(), "bounded": TransportBounded()}
    rows, preparation = [], []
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
                    for grip in (.08, .0):
                        for wrist in (False, True):
                            row = replay_transport(env, snapshot, grip, wrist)
                            row.update(controller=label, pose_index=pose_index, stage=stage)
                            rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Partial snapshot transport: 0.25s close, 1s move, 1.75s hold; not release/placement success",
            "move_request_m": [.04, -.02, 0.],
            "wrist_pulse": "Optional +0.05rad/step for 5 steps, then -0.05rad/step for 5 steps",
            "physics_parameters_changed": False,
            "monitor_history": "Grasp/lift flags reconstructed from start contact/clearance, not complete task history",
            "interface_signatures": {name: env.interface_signature for name, env in envs.items()},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_gripper_transport.py", "scripts/check_gripper_hold.py",
                                           "scripts/check_hold_drift.py", "scripts/check_wrist_rollout.py",
                                           "scripts/check_wrist_tracking.py", "scripts/check_control_sweep.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py",
                                           "edl_advanced/env.py", "edl_advanced/control_candidate.py", "configs/advanced.json"]},
            "mujoco_version": mujoco.__version__, "preparation": preparation, "rows": rows,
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
    print(f"Completed {len(report['rows'])} transport comparisons; {args.output}")


if __name__ == "__main__":
    main()
