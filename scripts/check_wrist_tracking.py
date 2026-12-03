"""Wrist amplitude and fixed-target settling on physical grasp snapshots.

The first step uses the environment's normal controller. Subsequent physics
steps hold that exact actuator target, rather than applying repeated actions
or reanchoring a zero action at the measured pose. This is a diagnostic, not
a learned policy rollout or full task success evaluation.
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

from edl_advanced.env import AdvancedEnv
from edl_advanced.control_candidate import BoundedControlCandidate
from scripts.check_control_sweep import SnapshotDiagnostic


class SnapshotReady(Exception):
    pass


class WristSnapshots(SnapshotDiagnostic):
    def stage(self, *args, **kwargs):
        result = super().stage(*args, **kwargs)
        if args[2] == "transport_4":
            raise SnapshotReady()
        return result


def fk_position(env, command):
    data = mujoco.MjData(env.model)
    mujoco.mj_copyData(data, env.model, env.data)
    data.qpos[env.qadr] = command
    mujoco.mj_forward(env.model, data)
    return data.site_xpos[env.eef].copy()


def track(env, snapshot, action, times=(.05, .10, .25, .50)):
    """Replay one initial state, then settle toward a constant command."""
    action = np.clip(np.asarray(action, dtype=np.float32), -1., 1.)
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    before = env._state()
    previous_command = env.data.ctrl[env.actuators].copy()
    previous_fk = fk_position(env, previous_command)
    command = env._command(action)
    command_fk = fk_position(env, command)
    row = {
        "initial_both_jaws_loaded": bool(before["both_jaws_loaded"]),
        "initial_eef_xyz_m": before["eef_xyz"].tolist(),
        "initial_joint_velocity_rad_s": env.data.qvel[env.dadr].tolist(),
        "initial_existing_target_tracking_error_m": float(np.linalg.norm(before["eef_xyz"] - previous_fk)),
        "requested_action": np.asarray(action).tolist(),
        "command_rad": command.tolist(),
        "command_delta_from_measured_rad": (command - before["joint_positions"]).tolist(),
        "command_delta_from_previous_target_rad": (command - previous_command).tolist(),
        "command_fk_displacement_m": float(np.linalg.norm(command_fk - before["eef_xyz"])),
        "ik_rejected": bool(env.ik_rejected),
        "accepted_scale": getattr(env, "accepted_scale", None),
        "samples": [],
    }
    started = env.data.time
    # env.step uses the same deterministic command and normal target blending.
    _, _, _, _, info = env.step(action)
    row["first_step_termination_reason"] = info["termination_reason"]
    np.testing.assert_allclose(env.data.ctrl[env.actuators], command, atol=1e-12)
    loaded_lost = False
    unsafe_seen = False
    for duration in times:
        target_time = started + duration
        if duration < env.control["frame_skip"] * env.model.opt.timestep - 1e-9:
            raise ValueError("Sample time cannot precede the first environment step")
        while env.data.time < target_time - 1e-9:
            env.data.ctrl[env.actuators] = command
            mujoco.mj_step(env.model, env.data)
            mujoco.mj_forward(env.model, env.data)
            if (not np.all(np.isfinite(env.data.qpos))
                    or not np.all(np.isfinite(env.data.qvel)) or np.any(env.data.warning.number)):
                raise RuntimeError("Invalid MuJoCo state or solver warning during settling")
            state = env._state()
            loaded_lost |= before["both_jaws_loaded"] and not state["both_jaws_loaded"]
            unsafe_seen |= state["unsafe_collision"]
        state = env._state()
        loaded_lost |= before["both_jaws_loaded"] and not state["both_jaws_loaded"]
        unsafe_seen |= state["unsafe_collision"]
        row["samples"].append({
            "elapsed_s": float(env.data.time - started),
            "tracking_error_m": float(np.linalg.norm(state["eef_xyz"] - command_fk)),
            "eef_displacement_m": float(np.linalg.norm(state["eef_xyz"] - before["eef_xyz"])),
            "joint_error_rad": (state["joint_positions"] - command).tolist(),
            "both_jaws_loaded": bool(state["both_jaws_loaded"]),
            "clearance_m": state["clearance_m"],
            "unsafe_collision": bool(state["unsafe_collision"]),
        })
    row["contact_lost_at_or_after_first_sample"] = bool(loaded_lost)
    row["unsafe_at_or_after_first_sample"] = bool(unsafe_seen)
    return row


def inspect():
    envs = {"v2": AdvancedEnv(), "candidate": BoundedControlCandidate()}
    rows, preparation = [], []
    try:
        for pose_index, pose in enumerate(([.3, 0., 0.], [.32, .045, -.7])):
            diagnostic = WristSnapshots(*pose, envs["v2"].model)
            error = None
            try:
                diagnostic.run_pick_place(*pose)
            except SnapshotReady:
                pass
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
            selected = [(name, data) for name, data in diagnostic.snapshots
                        if name in ("close", "hold_lift", "transport_4")]
            preparation.append({"pose": pose, "error": error,
                                "selected_stages": [name for name, _ in selected]})
            for stage, snapshot in selected:
                for label, env in envs.items():
                    lo, hi = env.control["gripper_range_rad"]
                    grip = np.clip(2 * (snapshot.qpos[env.qadr[-1]] - lo) / (hi - lo) - 1, -1, 1)
                    for axis in (3, 4):
                        for amplitude in (0., -.25, .25, -.5, .5, -1., 1.):
                            action = np.zeros(6)
                            action[axis], action[-1] = amplitude, grip
                            row = track(env, snapshot, action)
                            row.update(pose_index=pose_index, stage=stage,
                                       controller=label, wrist_axis=axis,
                                       wrist_request_rad=amplitude * env.control["wrist_scale_rad"][axis - 3])
                            rows.append(row)
            print(f"pose {pose_index}: {len(selected)} stages; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "One normal action followed by fixed-target settling; no repeated wrist action or full task evaluation",
            "contact_sampling": "First sample at 0.05s; every physics step after that. Transient contact changes within first step are not measured.",
            "cube_attachment_added": False, "physics_parameters_changed": False,
            "preparation": preparation, "rows": rows,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_wrist_tracking.py", "scripts/check_control_sweep.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py", "edl_advanced/env.py",
                                           "edl_advanced/control_candidate.py", "configs/advanced.json"]},
            "interface_signatures": {name: env.interface_signature for name, env in envs.items()},
            "mujoco_version": mujoco.__version__,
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
    result = inspect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Completed {len(result['rows'])} probes; {args.output}")


if __name__ == "__main__":
    main()
