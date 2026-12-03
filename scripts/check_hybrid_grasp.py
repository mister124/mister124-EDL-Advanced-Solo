"""Aligned grasp followed by the original shaft-axis transport planner.

An oracle planner experiment through candidate 6D steps, not RL. Initial
grasp faces are aligned; later waypoints use the original shaft-axis vector
constraint so a fixed global jaw heading does not constrain the whole route.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_yaw_aligned_grasp import AlignedMission
from scripts.check_failed_grasp_contacts import ContactCandidate
from scripts.check_candidate_mission import MissionFinished
from scripts.test_pick_place import PickPlaceDiagnostic


class HybridMission(AlignedMission):
    def __init__(self, env, pose, grasp_height=.014):
        if not np.isfinite(grasp_height) or not .004 <= grasp_height <= .014:
            raise ValueError("Grasp height outside diagnostic workspace limits")
        self.grasp_height = float(grasp_height)
        super().__init__(env, pose)

    def solve_point(self, target, axis_target, local, seed):
        if not self.stages:
            requested = np.asarray(target).copy()
            if abs(requested[2] - .014) < 1e-9:
                requested[2] = self.grasp_height
            return super().solve_point(requested, axis_target, local, seed)
        return PickPlaceDiagnostic.solve_point(self, target, axis_target, local, seed)


def trial(pose, seed, trace_all_transport=False, grasp_height=.014):
    env = ContactCandidate()
    env.trace_all_transport = trace_all_transport
    mission = None
    reason = ""
    try:
        mission = HybridMission(env, pose, grasp_height=grasp_height)
        mission.run_pick_place(*pose)
    except (MissionFinished, RuntimeError, ValueError) as exc:
        reason = str(exc)
    finally:
        env.close()
    return {"seed": seed, "initial_pose": pose, "success": bool(env.monitor.success),
            "reason": reason, "time_s": float(env.data.time), "hold_elapsed_s": env.monitor.hold_elapsed_s,
            "grasped": env.monitor.grasped, "lifted": env.monitor.lifted,
            "unsafe_event_steps": env.unsafe_event_steps,
            "planned_grasp_xy_m": mission.aligned_xy.tolist() if mission else None,
            "stages": mission.stages if mission else [],
            "control_trace": mission.control_trace if mission else [],
            "contact_trace": env.contact_trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=12200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-all-transport", action="store_true", help="Record detailed contacts also after the second transport segment")
    parser.add_argument("--grasp-height", type=float, choices=(.010, .012, .014), default=.014,
                        help="Initial grasp EEF height only; default remains 14mm")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    if not 1 <= args.episodes <= 10 or args.seed_start < 10:
        parser.error("Use 1..10 episodes and seeds >=10")
    if args.source_report:
        source = json.loads(args.source_report.read_text(encoding="utf-8"))
        cases = [(r["seed"], r["initial_pose"]) for r in source["trials"] if not r["success"]]
        if not cases:
            parser.error("No failed cases")
    else:
        cases = []
        for index in range(args.episodes):
            seed = args.seed_start + index
            rng = np.random.default_rng(seed)
            pose = [.3, 0., 0.] if index == 0 else [float(rng.uniform(.27, .33)), float(rng.uniform(-.06, .06)), float(rng.uniform(-np.pi, np.pi))]
            cases.append((seed, pose))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        rows = []
        for seed, pose in cases:
            print(f"hybrid seed={seed} pose={pose}", flush=True)
            row = trial(pose, seed, trace_all_transport=args.trace_all_transport, grasp_height=args.grasp_height)
            rows.append(row)
            print(f"success={row['success']} reason={row['reason']} time={row['time_s']:.3f} unsafe_steps={row['unsafe_event_steps']}", flush=True)
        json.dump({
            "diagnostic_only": True, "rl_policy_used": False,
            "development_replay": bool(args.source_report),
            "trace_all_transport": args.trace_all_transport,
            "grasp_height_m": args.grasp_height,
            "scope": "Oracle face-aligned initial grasp, original shaft-axis planner for transport/lowering; all physical steps via candidate action6",
            "source_report": str(args.source_report) if args.source_report else None,
            "physics_parameters_changed": False, "default_environment_changed": False,
            "scripted_successes": sum(r["success"] for r in rows), "trials": rows,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_hybrid_grasp.py", "scripts/check_yaw_aligned_grasp.py",
                                           "scripts/check_failed_grasp_contacts.py", "scripts/check_candidate_mission.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py", "edl_advanced/target_candidate.py",
                                           "edl_advanced/control_candidate.py", "edl_advanced/env.py", "edl_advanced/task.py", "configs/advanced.json"]},
        }, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
