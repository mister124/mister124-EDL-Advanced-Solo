"""Compare control on physical scripted-stage snapshots; no learned policy.

Each probe starts from an identical copied MuJoCo state. Snapshot preparation
uses the existing scripted controller, not either controller under comparison.
One environment step measures tracking separately from command FK accuracy.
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

from edl_advanced.control_candidate import BoundedControlCandidate
from edl_advanced.env import AdvancedEnv
from scripts.test_pick_place import PickPlaceDiagnostic


class SnapshotDiagnostic(PickPlaceDiagnostic):
    def __init__(self, *args):
        self.snapshots = []
        super().__init__(*args)

    def stage(self, *args, **kwargs):
        try:
            return super().stage(*args, **kwargs)
        finally:
            snapshot = mujoco.MjData(self.model)
            mujoco.mj_copyData(snapshot, self.model, self.data)
            self.snapshots.append((args[2], snapshot))


def actions():
    result = []
    for axis in range(5):
        for direction in (-1, 1):
            action = np.zeros(6, dtype=np.float32)
            action[axis] = direction
            result.append((f"axis_{axis}_{direction:+d}", action))
    for grip in (-1, 1):
        result.append((f"gripper_{grip:+d}", np.array([0., 0., 0., 0., 0., grip])))
    result.extend([
        ("mixed_close", np.array([1., -1., 1., -1., 1., -1.])),
        ("mixed_open", np.array([-1., 1., -1., 1., -1., 1.])),
    ])
    return result


def probe(env, snapshot, action):
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    # Axis/wrist probes retain the snapshot's measured gripper opening.
    command = env._command(action)
    fk = mujoco.MjData(env.model)
    mujoco.mj_copyData(fk, env.model, env.data)
    fk.qpos[env.qadr] = command
    mujoco.mj_forward(env.model, fk)
    command_xyz = fk.site_xpos[env.eef].copy()
    requested = np.clip(before["eef_xyz"] + action[:3] * env.control["position_scale_m"],
                        env.control["eef_low_m"], env.control["eef_high_m"])
    rejected = bool(env.ik_rejected)
    accepted_target = getattr(env, "accepted_target", None)
    arm_delta = np.abs(command[:3] - before["joint_positions"][:3])
    row = {
        "rejected": rejected,
        "command_in_joint_bounds": bool(np.all(command >= env.bounds[:, 0] - 1e-10)
                                        and np.all(command <= env.bounds[:, 1] + 1e-10)),
        "arm_step_limit_met": bool(np.all(arm_delta <= env.control["max_arm_delta_rad"] + 1e-10)),
        "full_request_fk_error_m": float(np.linalg.norm(command_xyz - requested)),
        "accepted_scale": getattr(env, "accepted_scale", None),
        "accepted_target_fk_error_m": (float(np.linalg.norm(command_xyz - accepted_target))
                                       if accepted_target is not None else None),
        "before_both_jaws_loaded": bool(before["both_jaws_loaded"]),
        "before_robot_contact": bool(before["robot_contact"]),
        "before_clearance_m": before["clearance_m"],
    }
    obs, reward, terminated, truncated, info = env.step(action)
    after = env._state()
    row.update(
        physical_tracking_error_m=float(np.linalg.norm(after["eef_xyz"] - command_xyz)),
        physical_full_request_error_m=float(np.linalg.norm(after["eef_xyz"] - requested)),
        after_both_jaws_loaded=bool(after["both_jaws_loaded"]),
        after_unsafe_collision=bool(after["unsafe_collision"]),
        after_clearance_m=after["clearance_m"],
        finite=bool(np.all(np.isfinite(obs)) and np.isfinite(reward)),
        physics_elapsed_s=after["time_s"] - before["time_s"],
        termination_reason=info["termination_reason"],
    )
    return row


def summarize(rows, tolerance):
    accepted = [r for r in rows if not r["rejected"]]
    return {
        "probes": len(rows), "accepted": len(accepted),
        "joint_bound_violations": sum(not r["command_in_joint_bounds"] for r in rows),
        "arm_step_violations": sum(not r["arm_step_limit_met"] for r in rows),
        "accepted_target_fk_violations": sum(
            r["accepted_target_fk_error_m"] > tolerance + 1e-10
            for r in accepted if r["accepted_target_fk_error_m"] is not None),
        "max_full_request_fk_error_m": max(r["full_request_fk_error_m"] for r in rows),
        "max_physical_tracking_error_m": max(r["physical_tracking_error_m"] for r in rows),
        "loaded_contact_probes": sum(r["before_both_jaws_loaded"] for r in rows),
        "loaded_contact_lost_after_one_step": sum(
            r["before_both_jaws_loaded"] and not r["after_both_jaws_loaded"] for r in rows),
        "unsafe_collision_after_one_step": sum(r["after_unsafe_collision"] for r in rows),
        "nonfinite_probes": sum(not r["finite"] for r in rows),
    }


def inspect():
    envs = {"v2": AdvancedEnv(), "candidate": BoundedControlCandidate()}
    rows, preparations = [], []
    try:
        poses = [[.3, 0., 0.], [.28, -.045, .7], [.32, .045, -.7]]
        for pose_index, pose in enumerate(poses):
            diagnostic = SnapshotDiagnostic(*pose, envs["v2"].model)
            error = None
            try:
                diagnostic.run_pick_place(*pose)
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
            preparations.append({"pose": pose, "error": error,
                                 "captured_stages": [name for name, _ in diagnostic.snapshots]})
            for stage, snapshot in diagnostic.snapshots:
                low, high = envs["v2"].control["gripper_range_rad"]
                grip_action = float(np.clip(2 * (snapshot.qpos[envs["v2"].qadr[-1]] - low) / (high - low) - 1, -1, 1))
                for action_name, template in actions():
                    action = template.copy()
                    if action_name.startswith("axis"):
                        action[-1] = grip_action
                    for label, env in envs.items():
                        row = probe(env, snapshot, action)
                        row.update(controller=label, pose_index=pose_index, stage=stage,
                                   action_name=action_name, action=action.tolist())
                        rows.append(row)
            print(f"Prepared pose {pose_index}: {len(diagnostic.snapshots)} stages; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Independent one-step probes from scripted physical snapshots; not candidate pick/place success or hardware validation",
            "snapshot_state_copied": True, "cube_attachment_added": False,
            "mujoco_version": mujoco.__version__,
            "interface_signatures": {name: env.interface_signature for name, env in envs.items()},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_control_sweep.py", "scripts/test_pick_place.py",
                                           "scripts/test_grasp.py", "edl_advanced/env.py",
                                           "edl_advanced/control_candidate.py", "configs/advanced.json"]},
            "preparation": preparations,
            "summary": {label: summarize([r for r in rows if r["controller"] == label],
                                         env.control["ik_max_error_m"])
                        for label, env in envs.items()},
            "rows": rows,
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
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
