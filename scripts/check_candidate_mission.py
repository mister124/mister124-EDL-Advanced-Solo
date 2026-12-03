"""Whole scripted mission through candidate 6D actions; not a learned policy.

The existing oracle waypoint planner supplies desired tool/wrist poses, but
every actual physics step goes through WorldTargetCandidate.step(). Robot and
cube qpos are never assigned after reset. All failures remain in the report.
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
from scripts.test_pick_place import PickPlaceDiagnostic


class MissionFinished(Exception):
    pass


class CandidateMission(PickPlaceDiagnostic):
    def wrist_goal(self, target, name):
        """Planner wrist target hook for explicit diagnostic comparisons."""
        return target[3:5].copy()

    def __init__(self, env, pose, smooth=False):
        self.env = env
        self.smooth = smooth
        super().__init__(*pose, env.model)
        env.reset(seed=12000, options={"cube_pose": pose})
        self.data = env.data
        self.monitor = env.monitor
        self.task_state = env.task_state
        self.control_trace = []
        self.reset_record["cube_center_base_m"] = self.data.geom_xpos[self.cube].tolist()

    def move(self, target, seconds, name):
        probe = mujoco.MjData(self.model)
        mujoco.mj_copyData(probe, self.model, self.data)
        probe.qpos[self.qadr] = target
        mujoco.mj_forward(self.model, probe)
        goal = probe.site_xpos[self.eef].copy()
        grip = 0. if target[-1] <= .08 + 1e-9 else float(target[-1])
        lo, hi = self.env.control["gripper_range_rad"]
        minimum = float("inf")
        started = self.data.time
        count = round(seconds / (self.env.control["frame_skip"] * self.model.opt.timestep))
        start_xyz = self.env.target_anchor.copy()
        start_wrist = self.data.qpos[self.qadr[3:5]].copy()
        wrist_goal = self.wrist_goal(target, name)
        for index in range(count):
            blend = min(1., (index + 1) / (count * .7)) if self.smooth else 1.
            requested_xyz = start_xyz + blend * (goal - start_xyz)
            requested_wrist = start_wrist + blend * (wrist_goal - start_wrist)
            action = np.zeros(6, dtype=np.float32)
            action[:3] = np.clip((requested_xyz - self.env.target_anchor) / self.env.control["position_scale_m"], -1., 1.)
            action[3:5] = np.clip((requested_wrist - self.data.qpos[self.qadr[3:5]]) /
                                       self.env.control["wrist_scale_rad"], -.5, .5)
            action[-1] = 2 * (grip - lo) / (hi - lo) - 1
            _, _, terminated, truncated, info = self.env.step(action)
            self.task_state = self.env.task_state
            state = self.env._state()
            minimum = min(minimum, state["clearance_m"])
            self.control_trace.append({
                "stage": name, "time_s": float(self.data.time), "action": action.tolist(),
                "desired_eef_xyz_m": goal.tolist(), "eef_xyz_m": state["eef_xyz"].tolist(),
                "tracked_waypoint_xyz_m": requested_xyz.tolist(),
                "anchor_xyz_m": self.env.target_anchor.tolist(),
                "goal_error_m": float(np.linalg.norm(goal - state["eef_xyz"])),
                "ik_rejected": bool(self.env.ik_rejected),
                "lead_limited": bool(self.env.target_lead_limited),
                "both_jaws_loaded": bool(state["both_jaws_loaded"]),
                "termination_reason": info["termination_reason"],
            })
            if self.monitor.success and self.success_time is None:
                self.success_time = float(self.data.time)
            if terminated or truncated:
                break
        return {"name": name, "start_time_s": float(started), "end_time_s": float(self.data.time),
                "minimum_clearance_m": minimum, "end_state": self.physical_state(),
                "desired_eef_xyz_m": goal.tolist(), "task": dict(self.task_state),
                "final_goal_error_m": float(np.linalg.norm(goal - self.data.site_xpos[self.eef]))}

    def stage(self, q, seconds, name, require_held=False):
        result = self.move(q, seconds, name)
        self.stages.append(result)
        if self.env._done:
            raise MissionFinished(self.control_trace[-1]["termination_reason"])
        if require_held and not result["end_state"]["both_jaws_loaded"]:
            raise RuntimeError(f"lost_grasp:{name}")
        if require_held and name.startswith("transport") and result["minimum_clearance_m"] < .001:
            raise RuntimeError(f"surface_contact_during_transport:{name}")
        return result


def trial(pose, seed, smooth=False):
    env = WorldTargetCandidate()
    diagnostic = None
    reason = ""
    try:
        diagnostic = CandidateMission(env, pose, smooth=smooth)
        diagnostic.run_pick_place(*pose)
    except (MissionFinished, RuntimeError, ValueError) as exc:
        reason = str(exc)
    finally:
        env.close()
    return {
        "seed": seed, "initial_pose": pose, "reason": reason,
        "success": bool(env.monitor.success), "grasped": bool(env.monitor.grasped),
        "lifted": bool(env.monitor.lifted), "hold_elapsed_s": env.monitor.hold_elapsed_s,
        "time_s": float(env.data.time), "interface_signature": env.interface_signature,
        "stages": diagnostic.stages if diagnostic else [],
        "control_trace": diagnostic.control_trace if diagnostic else [],
        "final_state": diagnostic.physical_state() if diagnostic else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=3, help="Central case plus seeded validation cases")
    parser.add_argument("--seed-start", type=int, default=12000)
    parser.add_argument("--smooth-waypoints", action="store_true", help="Ramp XYZ/wrist goals over 70 percent of each stage")
    parser.add_argument("--replay-failures", type=Path, help="Development replay of failures in an existing report")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    if not 1 <= args.episodes <= 10 or args.seed_start < 10:
        parser.error("Use 1..10 episodes and validation seeds >=10")
    results = []
    if args.replay_failures:
        prior = json.loads(args.replay_failures.read_text(encoding="utf-8"))
        cases = [(r["seed"], r["initial_pose"]) for r in prior["trials"] if not r["success"]]
        if not cases:
            parser.error("No failed trials to replay")
    else:
        cases = []
        for index in range(args.episodes):
            seed = args.seed_start + index
            rng = np.random.default_rng(seed)
            pose = [.3, 0., 0.] if index == 0 else [float(rng.uniform(.27, .33)), float(rng.uniform(-.06, .06)), float(rng.uniform(-np.pi, np.pi))]
            cases.append((seed, pose))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the output path before running; never overwrite earlier trials.
    with args.output.open("x", encoding="utf-8") as stream:
        for index, (seed, pose) in enumerate(cases):
            print(f"Mission {index + 1}/{len(cases)}: {pose}", flush=True)
            row = trial(pose, seed, smooth=args.smooth_waypoints)
            results.append(row)
            print(f"Result: success={row['success']} reason={row['reason']}", flush=True)
        json.dump({
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Oracle desired waypoints tracked exclusively by candidate 6D actions from initial reset",
            "cube_qpos_writes_after_reset": 0, "robot_qpos_writes_after_reset": 0,
            "attachment_added": False, "default_environment_changed": False,
            "grip_close_rad": .0, "wrist_request_cap_rad_per_step": .05,
            "smooth_waypoints": args.smooth_waypoints,
            "replayed_failures_from": str(args.replay_failures) if args.replay_failures else None,
            "scripted_successes": sum(r["success"] for r in results), "trials": results,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_candidate_mission.py", "scripts/test_pick_place.py",
                                           "scripts/test_grasp.py", "edl_advanced/target_candidate.py",
                                           "edl_advanced/control_candidate.py", "edl_advanced/env.py",
                                           "edl_advanced/task.py", "configs/advanced.json"]},
        }, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
