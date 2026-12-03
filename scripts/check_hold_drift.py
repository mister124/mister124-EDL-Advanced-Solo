"""Separate zero-action reanchoring from constant arm-target holding.

Diagnostic-only modes keep the same fixed gripper request and physics, and
run normal environment steps. Only the source of the five arm/wrist targets
differs. No training/evaluation entry point selects these modes.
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

from scripts.check_wrist_rollout import ObservedV2, ObservedBounded
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady


class DiagnosticTargetHold:
    diagnostic_hold_mode = "measured_zero"
    diagnostic_hold_target = None

    def interface_spec(self):
        spec = super().interface_spec()
        spec["diagnostic_target_hold"] = self.diagnostic_hold_mode
        return spec

    def _command(self, action):
        if self.diagnostic_hold_mode == "measured_zero":
            return super()._command(action)
        if np.any(np.asarray(action)[:5] != 0):
            raise ValueError("Fixed-target diagnostic accepts only zero arm/wrist actions")
        if self.diagnostic_hold_target is None:
            raise RuntimeError("Initialize the diagnostic target from a physical snapshot")
        low, high = self.control["gripper_range_rad"]
        grip = low + (action[-1] + 1.) * .5 * (high - low)
        command = np.r_[self.diagnostic_hold_target[:5], grip]
        self.ik_rejected = False
        # No IK solve is performed in this diagnostic mode.
        self.last_ik_error = 0.
        return np.clip(command, self.bounds[:, 0], self.bounds[:, 1])


class HoldV2(DiagnosticTargetHold, ObservedV2):
    pass


class HoldBounded(DiagnosticTargetHold, ObservedBounded):
    pass


def replay(env, snapshot, mode, steps=60, gripper_source="measured"):
    if mode not in ("measured_zero", "latch_measured", "previous_target"):
        raise ValueError("Unknown hold mode")
    if gripper_source not in ("measured", "previous_target"):
        raise ValueError("Unknown gripper target source")
    env.record_physics = False
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    env.monitor.grasped = bool(before["both_jaws_loaded"])
    env.monitor.lifted = bool(before["both_jaws_loaded"] and before["clearance_m"] >= .01
                              and not before["floor_contact"])
    env.diagnostic_hold_mode = mode
    env.diagnostic_hold_target = (env.data.ctrl[env.actuators].copy()
                                  if mode == "previous_target" else before["joint_positions"].copy())
    low, high = env.control["gripper_range_rad"]
    action = np.zeros(6, dtype=np.float32)
    grip = (snapshot.ctrl[env.actuators[-1]] if gripper_source == "previous_target"
            else before["joint_positions"][-1])
    action[-1] = np.clip(2 * (grip - low) / (high - low) - 1, -1, 1)
    env.contact_lost = env.unsafe_seen = env.floor_seen = False
    env.minimum_clearance = before["clearance_m"]
    env.record_physics = True
    started = env.data.time
    samples = []
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step(action)
        after = env._state()
        if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
            raise RuntimeError("Nonfinite diagnostic observation or reward")
        samples.append({
            "elapsed_s": float(env.data.time - started),
            "eef_displacement_m": (after["eef_xyz"] - before["eef_xyz"]).tolist(),
            "eef_drift_m": float(np.linalg.norm(after["eef_xyz"] - before["eef_xyz"])),
            "cube_displacement_m": (after["cube_xyz"] - before["cube_xyz"]).tolist(),
            "cube_drift_m": float(np.linalg.norm(after["cube_xyz"] - before["cube_xyz"])),
            "arm_target_rad": env.data.ctrl[env.actuators[:5]].tolist(),
            "both_jaws_loaded": bool(after["both_jaws_loaded"]),
            "clearance_m": after["clearance_m"],
            "termination_reason": info["termination_reason"],
        })
        if terminated or truncated:
            break
    env.record_physics = False
    return {
        "mode": mode, "requested_steps": steps, "completed_steps": len(samples),
        "gripper_target_source": gripper_source,
        "initial_gripper_measured_rad": float(before["joint_positions"][-1]),
        "initial_gripper_previous_target_rad": float(snapshot.ctrl[env.actuators[-1]]),
        "initial_loaded": bool(before["both_jaws_loaded"]),
        "interface_signature": env.interface_signature,
        "fixed_gripper_action": float(action[-1]),
        "initial_arm_measured_rad": before["joint_positions"][:5].tolist(),
        "initial_arm_previous_target_rad": snapshot.ctrl[env.actuators[:5]].tolist(),
        "contact_lost": bool(env.contact_lost), "floor_contact_seen": bool(env.floor_seen),
        "unsafe_collision_seen": bool(env.unsafe_seen),
        "minimum_clearance_m": env.minimum_clearance,
        "max_eef_drift_m": max(s["eef_drift_m"] for s in samples),
        "max_cube_drift_m": max(s["cube_drift_m"] for s in samples),
        "termination_reason": samples[-1]["termination_reason"], "samples": samples,
    }


def inspect(gripper_source="measured"):
    envs = {"v2": HoldV2(), "bounded": HoldBounded()}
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
                    for mode in ("measured_zero", "latch_measured", "previous_target"):
                        row = replay(env, snapshot, mode, gripper_source=gripper_source)
                        row.update(controller=label, pose_index=pose_index, stage=stage)
                        rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Partial physical snapshot replays, zero arm/wrist input, up to 3s at 20Hz; not full task success",
            "fixed_gripper_request_identical_across_modes": True,
            "gripper_target_source": gripper_source,
            "monitor_history": "Grasp/lift flags reconstructed from snapshot contact/clearance; full history not restored",
            "physics_observation": "Contacts/floor/unsafe/clearance at every physics step",
            "physics_parameters_changed": False, "preparation": preparation, "rows": rows,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_hold_drift.py", "scripts/check_wrist_rollout.py",
                                           "scripts/check_wrist_tracking.py", "scripts/check_control_sweep.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py",
                                           "edl_advanced/env.py", "edl_advanced/control_candidate.py", "configs/advanced.json"]},
            "mujoco_version": mujoco.__version__,
        }
    finally:
        for env in envs.values():
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gripper-target", choices=("measured", "previous_target"), default="measured")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    report = inspect(gripper_source=args.gripper_target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Completed {len(report['rows'])} drift replays; {args.output}")


if __name__ == "__main__":
    main()
