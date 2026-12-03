"""Scripted feasibility of the exact bounded training environment, not RL.

The hybrid oracle planner supplies tool/wrist goals. Actions are computed from
measured EEF/joints without a world-target anchor. Only env.step(action6)
advances the live robot/cube; IK/planning writes use separate probe data.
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

from edl_advanced.environment_factory import make_environment
from scripts.check_candidate_mission import MissionFinished
from scripts.check_hybrid_grasp import HybridMission


class BoundedMission(HybridMission):
    def move(self, target, seconds, name):
        probe = mujoco.MjData(self.model)
        mujoco.mj_copyData(probe, self.model, self.data)
        probe.qpos[self.qadr] = target
        mujoco.mj_forward(self.model, probe)
        goal = probe.site_xpos[self.eef].copy()
        wrist_goal = self.wrist_goal(target, name)
        grip = 0. if target[-1] <= .08 + 1e-9 else float(target[-1])
        lo, hi = self.env.control["gripper_range_rad"]
        started = float(self.data.time)
        count = max(1, round(seconds / (self.env.control["frame_skip"] * self.model.opt.timestep)))
        minimum = float("inf")
        for _ in range(count):
            measured_eef = self.data.site_xpos[self.eef].copy()
            action = np.zeros(6, dtype=np.float32)
            action[:3] = np.clip((goal - measured_eef) / self.env.control["position_scale_m"], -1., 1.)
            action[3:5] = np.clip((wrist_goal - self.data.qpos[self.qadr[3:5]]) /
                                    self.env.control["wrist_scale_rad"], -.5, .5)
            action[-1] = 2 * (grip - lo) / (hi - lo) - 1
            _, _, terminated, truncated, info = self.env.step(action)
            self.task_state = self.env.task_state
            state = self.env._state()
            minimum = min(minimum, state["clearance_m"])
            self.control_trace.append({
                "stage": name, "time_s": float(self.data.time), "action": action.tolist(),
                "desired_eef_xyz_m": goal.tolist(), "eef_xyz_m": state["eef_xyz"].tolist(),
                "goal_error_m": float(np.linalg.norm(goal - state["eef_xyz"])),
                "wrist_goal_rad": wrist_goal.tolist(),
                "wrist_error_rad": (wrist_goal - state["joint_positions"][3:5]).tolist(),
                "ik_rejected": bool(self.env.ik_rejected),
                "accepted_scale": float(self.env.accepted_scale),
                "final_command_fk_error_m": float(self.env.last_ik_error),
                "both_jaws_loaded": bool(state["both_jaws_loaded"]),
                "fixed_jaw_force_n": float(state["fixed_jaw_force_n"]),
                "moving_jaw_force_n": float(state["moving_jaw_force_n"]),
                "clearance_m": float(state["clearance_m"]),
                "unsafe_collision": bool(state["unsafe_collision"]),
                "termination_reason": info["termination_reason"],
            })
            if self.monitor.success and self.success_time is None:
                self.success_time = float(self.data.time)
            if terminated or truncated:
                break
        return {"name": name, "start_time_s": started, "end_time_s": float(self.data.time),
                "minimum_clearance_m": minimum, "end_state": self.physical_state(),
                "desired_eef_xyz_m": goal.tolist(), "task": dict(self.task_state),
                "final_goal_error_m": float(np.linalg.norm(goal - self.data.site_xpos[self.eef]))}


def trial(pose, seed):
    env = make_environment("bounded")
    mission = None
    reason = ""
    try:
        mission = BoundedMission(env, pose)
        mission.run_pick_place(*pose)
    except (MissionFinished, RuntimeError, ValueError) as exc:
        reason = str(exc)
    finally:
        env.close()
    trace = mission.control_trace if mission else []
    return {
        "seed": seed, "environment_reset_seed": 12000, "initial_pose": pose,
        "success": bool(env.monitor.success), "reason": reason,
        "time_s": float(env.data.time), "grasped": bool(env.monitor.grasped),
        "lifted": bool(env.monitor.lifted), "hold_elapsed_s": env.monitor.hold_elapsed_s,
        "controller": "bounded", "interface_signature": env.interface_signature,
        "unsafe_control_steps": sum(row["unsafe_collision"] for row in trace),
        "ik_rejected_control_steps": sum(row["ik_rejected"] for row in trace),
        "stages": mission.stages if mission else [], "control_trace": trace,
        "final_state": mission.physical_state() if mission else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed-start", type=int, default=12400)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    partial = args.output.with_suffix(".trials.jsonl")
    if args.output.exists() or partial.exists():
        parser.error("Output exists; choose a new path")
    if not 1 <= args.episodes <= 10 or args.seed_start < 10:
        parser.error("Use 1..10 episodes and validation seeds >=10")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    # Preserve completed cases even if a later case is interrupted.
    with partial.open("x", encoding="utf-8") as stream:
        for index in range(args.episodes):
            seed = args.seed_start + index
            rng = np.random.default_rng(seed)
            pose = [.3, 0., 0.] if index == 0 else [float(rng.uniform(.27, .33)),
                    float(rng.uniform(-.06, .06)), float(rng.uniform(-np.pi, np.pi))]
            print(f"bounded mission seed={seed} pose={pose}", flush=True)
            row = trial(pose, seed)
            stream.write(json.dumps(row, allow_nan=False) + "\n"); stream.flush()
            rows.append(row)
            print(f"success={row['success']} grasped={row['grasped']} lifted={row['lifted']} reason={row['reason']} time={row['time_s']:.3f}", flush=True)
    report = {
        "diagnostic_only": True, "rl_policy_used": False, "controller": "bounded",
        "scope": "Hybrid oracle waypoints, measured-state feedback, exact bounded training controller",
        "world_target_anchor_used": False, "physics_parameters_changed": False,
        "robot_qpos_writes_after_reset": 0, "cube_qpos_writes_after_reset": 0,
        "attachment_added": False, "default_environment_changed": False,
        "grip_close_rad": 0., "wrist_request_cap_rad_per_step": .05,
        "stage_durations": "original fixed hybrid stage durations",
        "scripted_successes": sum(row["success"] for row in rows), "trials": rows,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                           for name in ["scripts/check_bounded_mission.py", "scripts/check_hybrid_grasp.py",
                                        "scripts/check_yaw_aligned_grasp.py", "scripts/check_failed_grasp_contacts.py",
                                        "scripts/check_candidate_mission.py", "scripts/test_pick_place.py",
                                        "scripts/test_grasp.py", "edl_advanced/environment_factory.py",
                                        "edl_advanced/control_candidate.py", "edl_advanced/env.py",
                                        "edl_advanced/task.py", "configs/advanced.json"]},
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Scripted bounded mission: {report['scripted_successes']}/{len(rows)}; {args.output}", flush=True)


if __name__ == "__main__":
    main()
