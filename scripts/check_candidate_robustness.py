"""Direction sweeps and explicit command-delay / solver-rejection injections.

Faults are diagnostic overrides, not model physics changes or measured real
hardware faults. All physical snapshot copies happen before each trial.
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

from edl_advanced.target_candidate import WorldTargetCandidate
from scripts.check_wrist_rollout import PhysicsObserver
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady


class StressCandidate(PhysicsObserver, WorldTargetCandidate):
    inject_delay = False
    inject_rejection = False

    def _command_fk_error(self, command, target):
        if self.inject_rejection:
            return 1.
        return super()._command_fk_error(command, target)

    def _command(self, action):
        computed = super()._command(action)
        if self.inject_delay:
            # Intentional post-controller fault: arm actuator targets are held
            # while the controller believes its computed command was issued.
            held = self.data.ctrl[self.actuators].copy()
            held[-1] = computed[-1]
            return held
        return computed


def replay(env, snapshot, axis, direction, fault="none", steps=20):
    env.record_physics = False
    env.inject_delay = env.inject_rejection = False
    env.reset(seed=20010, options={"cube_pose": [.3, 0., 0.]})
    mujoco.mj_copyData(env.data, env.model, snapshot)
    env.physics_steps = round(env.data.time / env.model.opt.timestep)
    env.reset_target_anchor()
    before = env._state()
    env.monitor.grasped = bool(before["both_jaws_loaded"])
    env.monitor.lifted = bool(before["both_jaws_loaded"] and before["clearance_m"] >= .01
                              and not before["floor_contact"])
    env.contact_lost = env.floor_seen = env.unsafe_seen = False
    env.minimum_clearance = before["clearance_m"]
    env.record_physics = True
    reference = before["eef_xyz"].copy()
    lo, hi = env.control["gripper_range_rad"]
    samples = []
    for index in range(steps):
        action = np.zeros(6, dtype=np.float32)
        action[axis] = direction * (.125 if axis == 2 else .25)
        if fault == "delay":
            action[axis] = direction  # Larger request to exercise the lead gate.
        action[-1] = 2 * (0. - lo) / (hi - lo) - 1
        env.inject_delay = fault == "delay" and index < 3
        env.inject_rejection = fault == "reject" and index < 3
        anchor_before = env.target_anchor.copy()
        reference = np.clip(reference + action[:3] * env.control["position_scale_m"],
                            env.control["eef_low_m"], env.control["eef_high_m"])
        obs, reward, terminated, truncated, info = env.step(action)
        state = env._state()
        if not np.all(np.isfinite(obs)) or not np.isfinite(reward):
            raise RuntimeError("Nonfinite robustness rollout")
        if env.ik_rejected:
            np.testing.assert_array_equal(env.target_anchor, anchor_before)
        samples.append({
            "index": index, "fault_active": env.inject_delay or env.inject_rejection,
            "lead_limited": bool(info["target_lead_limited"]), "ik_rejected": bool(env.ik_rejected),
            "anchor_xyz_m": env.target_anchor.tolist(), "eef_xyz_m": state["eef_xyz"].tolist(),
            "anchor_lead_m": float(np.linalg.norm(env.target_anchor - state["eef_xyz"])),
            "reference_error_m": float(np.linalg.norm(reference - state["eef_xyz"])),
            "termination_reason": info["termination_reason"],
        })
        if terminated or truncated:
            break
    env.inject_delay = env.inject_rejection = env.record_physics = False
    return {
        "axis": axis, "direction": direction, "fault": fault,
        "requested_steps": steps, "completed_steps": len(samples),
        "contact_lost": bool(env.contact_lost), "floor_contact_seen": bool(env.floor_seen),
        "unsafe_collision_seen": bool(env.unsafe_seen), "minimum_clearance_m": env.minimum_clearance,
        "max_reference_error_m": max(s["reference_error_m"] for s in samples),
        "max_anchor_lead_m": max(s["anchor_lead_m"] for s in samples),
        "final_anchor_lead_m": samples[-1]["anchor_lead_m"],
        "lead_limited_steps": sum(s["lead_limited"] for s in samples),
        "rejected_steps": sum(s["ik_rejected"] for s in samples),
        "accepted_after_fault": any(not s["fault_active"] and not s["ik_rejected"] for s in samples),
        "termination_reason": samples[-1]["termination_reason"], "samples": samples,
    }


def inspect():
    env = StressCandidate()
    rows, preparation = [], []
    try:
        for pose_index, pose in enumerate(([.3, 0., 0.], [.32, .045, -.7])):
            diagnostic = WristSnapshots(*pose, env.model)
            error = None
            try:
                diagnostic.run_pick_place(*pose)
            except SnapshotReady:
                pass
            except (RuntimeError, ValueError) as exc:
                error = str(exc)
            snapshots = [(name, data) for name, data in diagnostic.snapshots
                         if name in ("hold_lift", "transport_4")]
            preparation.append({"pose": pose, "error": error, "stages": [name for name, _ in snapshots]})
            cases = [(axis, sign, "none") for axis in range(3) for sign in (-1, 1)]
            cases += [(0, 1, "delay"), (0, 1, "reject")]
            for stage, snapshot in snapshots:
                for axis, sign, fault in cases:
                    row = replay(env, snapshot, axis, sign, fault)
                    row.update(pose_index=pose_index, stage=stage)
                    rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Four physical snapshots, six directions and two injected fault cases, max 1s each",
            "faults": "First 3 steps: hold arm targets after controller calculation, or force FK acceptance check to reject. No physical parameter changes.",
            "fault_reference": "Reference includes rejected/paused requests; discarded increments are not promised to be replayed",
            "preparation": preparation, "rows": rows, "interface_signature": env.interface_signature,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_candidate_robustness.py", "edl_advanced/target_candidate.py",
                                           "edl_advanced/control_candidate.py", "edl_advanced/env.py",
                                           "scripts/check_wrist_rollout.py", "scripts/check_wrist_tracking.py",
                                           "scripts/check_control_sweep.py", "scripts/test_pick_place.py",
                                           "scripts/test_grasp.py", "configs/advanced.json"]},
        }
    finally:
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
    print(f"Completed {len(report['rows'])} robustness trials; {args.output}")


if __name__ == "__main__":
    main()
