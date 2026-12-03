"""Compare stored world targets against measured-pose delta control.

Uses the exact same transport harness with grip target 0 rad, and both wrist
programs. Snapshot preparation and fixed-arm close/hold phases are identical.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco

from edl_advanced.target_candidate import WorldTargetCandidate
from scripts.check_gripper_hold import ForceObserver
from scripts.check_wrist_rollout import PhysicsObserver
from scripts.check_gripper_transport import TransportPhases, TransportV2, TransportBounded, replay_transport
from scripts.check_wrist_tracking import WristSnapshots, SnapshotReady


class AccumulatedTransport(TransportPhases, ForceObserver, PhysicsObserver, WorldTargetCandidate):
    entering_move = False

    def _command(self, action):
        if self.fixed_arm_target is None:
            if not self.entering_move:
                self.reset_target_anchor()
                self.entering_move = True
        else:
            self.entering_move = False
        return super()._command(action)


def inspect():
    envs = {"v2": TransportV2(), "bounded": TransportBounded(), "world_target": AccumulatedTransport()}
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
                    for wrist in (False, True):
                        row = replay_transport(env, snapshot, .0, wrist)
                        row.update(controller=label, pose_index=pose_index, stage=stage,
                                   lead_limited_steps=getattr(env, "lead_limited_steps", None))
                        rows.append(row)
            print(f"pose {pose_index}: {len(snapshots)} snapshots; error={error}", flush=True)
        return {
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Same partial 3s transport replay: 0.25s fixed close, 1s IK movement, 1.75s fixed hold; no full task evaluation",
            "gripper_target_rad": .0, "move_request_m": [.04, -.02, 0.],
            "candidate_anchor_scope": "Initialized at first movement command; accumulates only during normal IK movement",
            "candidate_limitations": "Persistent anchor is not in current observation; no old policy reuse or default adoption",
            "physics_parameters_changed": False, "preparation": preparation, "rows": rows,
            "interface_signatures": {name: env.interface_signature for name, env in envs.items()},
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["edl_advanced/target_candidate.py", "edl_advanced/control_candidate.py",
                                           "edl_advanced/env.py", "scripts/check_target_accumulation.py",
                                           "scripts/check_gripper_transport.py", "scripts/check_gripper_hold.py",
                                           "scripts/check_hold_drift.py", "scripts/check_wrist_rollout.py",
                                           "scripts/check_wrist_tracking.py", "scripts/check_control_sweep.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py", "configs/advanced.json"]},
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
    report = inspect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Completed {len(report['rows'])} comparisons; {args.output}")


if __name__ == "__main__":
    main()
