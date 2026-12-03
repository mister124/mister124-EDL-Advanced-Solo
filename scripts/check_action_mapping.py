"""Inspect six Cartesian command directions at reset, without physics steps.

Reports command FK after all joint limits. This is an inspection, not a policy
evaluation or a proof that limits are respected during physical movement.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from edl_advanced.env import AdvancedEnv


def inspect(candidate=False):
    if candidate:
        from edl_advanced.control_candidate import BoundedControlCandidate
        env = BoundedControlCandidate()
    else:
        env = AdvancedEnv()
    rows = []
    try:
        for axis in range(3):
            for direction in (-1, 1):
                env.reset(seed=20010)
                start = env.data.site_xpos[env.eef].copy()
                action = np.zeros(6, dtype=np.float32)
                action[axis] = direction
                action[-1] = 1.
                command = env._command(action)
                probe = mujoco.MjData(env.model)
                probe.qpos[:] = env.data.qpos
                probe.qpos[env.qadr] = command
                mujoco.mj_forward(env.model, probe)
                requested = np.clip(start + action[:3] * env.control["position_scale_m"],
                                    env.control["eef_low_m"], env.control["eef_high_m"])
                actual = probe.site_xpos[env.eef].copy()
                delta = actual - start
                row = {
                    "axis": "XYZ"[axis], "direction": direction,
                    "ik_rejected": bool(env.ik_rejected),
                    "solver_error_m": float(env.last_ik_error),
                    "full_request_error_after_joint_limit_m": float(np.linalg.norm(requested - actual)),
                    "requested_xyz_m": requested.tolist(), "command_fk_xyz_m": actual.tolist(),
                    "fk_delta_m": delta.tolist(),
                    "direction_matches": bool(delta[axis] * direction > 0),
                }
                if candidate:
                    row["accepted_scale"] = env.accepted_scale
                    row["final_command_error_to_accepted_target_m"] = (
                        float(np.linalg.norm(env.accepted_target - actual))
                        if env.accepted_target is not None else None)
                rows.append(row)
        return {
            "diagnostic_only": True, "physics_step_used": False,
            "candidate_control_used": candidate,
            "interface_signature": env.interface_signature,
            "scope": "Reset pose only; wrists unchanged, gripper open; no live hardware",
            "environment_source_sha256": hashlib.sha256((ROOT / "edl_advanced/env.py").read_bytes()).hexdigest(),
            "candidate_source_sha256": (
                hashlib.sha256((ROOT / "edl_advanced/control_candidate.py").read_bytes()).hexdigest()
                if candidate else None),
            "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "ik_tolerance_m": env.control["ik_max_error_m"],
            "note": "Requested error is against the full request, including commands the IK may scale down. Inspect solver/command logic before treating this as a failed acceptance check.",
            "rows": rows,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true", help="Opt-in bounded IK/FK control experiment")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    result = inspect(candidate=args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
