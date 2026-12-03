"""Oracle yaw-aware grasp planning through candidate 6D control, not RL.

Use a cube face-normal nearest the radial approach for the closing direction.
IK tracks position, jaw heading, and the shaft's vertical component rather
than the original full shaft-axis vector. This is a planner experiment only.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_failed_grasp_contacts import ContactCandidate, ContactMission
from scripts.check_candidate_mission import MissionFinished


def wrap(angle):
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def grasp_plan(pose):
    x, y, yaw = pose
    radial = math.atan2(y, x)
    headings = [yaw + i * np.pi / 2 for i in range(4)]
    heading = min(headings, key=lambda a: abs(wrap(a - radial)))
    normal = np.array([np.cos(heading), np.sin(heading)])
    return np.array([x, y]) - .015 * normal, wrap(heading)


def cross_matrix(axis):
    x, y, z = axis
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class AlignedMission(ContactMission):
    def __init__(self, env, pose, relax_heading=False):
        self.aligned_xy, self.closing_heading = grasp_plan(pose)
        self.base_heading = self.closing_heading
        self.relax_heading = relax_heading
        self.heading_history = []
        super().__init__(env, pose, "yaw_aligned_faces")

    def solve_point(self, target, axis_target, local, seed):
        original_heading = self.closing_heading
        result = self._solve_fixed_heading(target, axis_target, local, seed)
        if not self.relax_heading or not self.stages or (result[1] <= .002 and result[2] <= .03):
            return result
        # Try a bounded heading relaxation only after exact aligned planning
        # fails, without changing joint limits or claiming a global IK proof.
        headings = [wrap(self.base_heading + np.deg2rad(offset))
                    for offset in range(-30, 31, 5)]
        headings.sort(key=lambda angle: abs(wrap(angle - original_heading)))
        for heading in headings:
            if abs(wrap(heading - original_heading)) < 1e-9:
                continue
            self.closing_heading = heading
            candidate = self._solve_fixed_heading(target, axis_target, local, seed)
            if candidate[1] <= .002 and candidate[2] <= .03:
                self.heading_history.append({"time_s": float(self.data.time),
                                             "after_stage": self.stages[-1]["name"],
                                             "target_xyz_m": np.asarray(target).tolist(),
                                             "heading_rad": heading})
                return candidate
        self.closing_heading = original_heading
        return result

    def _solve_fixed_heading(self, target, axis_target, local, seed):
        target = np.asarray(target).copy()
        if not self.stages:
            target[:2] = self.aligned_xy
        data = self.ik_data
        data.qpos[:] = self.data.qpos
        limits = self.env.bounds[:5]
        data.qpos[self.qadr[:5]] = np.clip(seed, limits[:, 0], limits[:, 1])
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)
        desired_vertical = float(axis_target[2])
        for _ in range(500):
            mujoco.mj_forward(self.model, data)
            rotation = data.xmat[self.gripper_body].reshape(3, 3)
            point = data.xpos[self.gripper_body] + rotation @ local
            closing = rotation[:, 0]
            shaft = rotation @ self.shaft_local
            heading_error = wrap(self.closing_heading - np.arctan2(closing[1], closing[0]))
            vertical_error = desired_vertical - shaft[2]
            position_error = target - point
            if np.linalg.norm(position_error) < 1e-5 and abs(heading_error) < 1e-4 and abs(vertical_error) < 1e-4:
                break
            mujoco.mj_jac(self.model, data, jp, jr, point, self.gripper_body)
            angular = jr[:, self.dadr[:5]]
            dc = -cross_matrix(closing) @ angular
            ds = -cross_matrix(shaft) @ angular
            heading_jac = (-closing[1] * dc[0] + closing[0] * dc[1]) / max(1e-8, float(closing[:2] @ closing[:2]))
            jac = np.vstack((jp[:, self.dadr[:5]], .05 * heading_jac, .05 * ds[2]))
            error = np.r_[position_error, .05 * heading_error, .05 * vertical_error]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(5), error)
            data.qpos[self.qadr[:5]] = np.clip(data.qpos[self.qadr[:5]] + np.clip(delta, -.08, .08),
                                              limits[:, 0], limits[:, 1])
        mujoco.mj_forward(self.model, data)
        rotation = data.xmat[self.gripper_body].reshape(3, 3)
        point = data.xpos[self.gripper_body] + rotation @ local
        heading_error = abs(wrap(self.closing_heading - np.arctan2(rotation[1, 0], rotation[0, 0])))
        vertical_error = abs(desired_vertical - float((rotation @ self.shaft_local)[2]))
        # Caller thresholds now refer to heading/vertical-component errors,
        # not the original full 3-vector shaft-axis error.
        return data.qpos[self.qadr[:5]].copy(), float(np.linalg.norm(target - point)), max(heading_error, vertical_error)


def trial(pose, seed, relax_heading=False):
    env = ContactCandidate()
    mission = None
    reason = ""
    try:
        mission = AlignedMission(env, pose, relax_heading=relax_heading)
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
            "planned_closing_heading_rad": mission.closing_heading if mission else None,
            "base_closing_heading_rad": mission.base_heading if mission else None,
            "heading_history": mission.heading_history if mission else [],
            "stages": mission.stages if mission else [],
            "control_trace": mission.control_trace if mission else [],
            "contact_trace": env.contact_trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, help="Replay failed development cases")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=12200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relax-heading", action="store_true", help="After grasp, allow up to 30 degrees heading relaxation for infeasible waypoints")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    if not 1 <= args.episodes <= 10 or args.seed_start < 10:
        parser.error("Use 1..10 episodes and seeds >=10")
    if args.source_report:
        source = json.loads(args.source_report.read_text(encoding="utf-8"))
        cases = [(r["seed"], r["initial_pose"]) for r in source["trials"] if not r["success"]]
        if not cases:
            parser.error("No failed development cases")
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
            print(f"yaw-aligned seed={seed} pose={pose}", flush=True)
            row = trial(pose, seed, relax_heading=args.relax_heading)
            rows.append(row)
            print(f"success={row['success']} reason={row['reason']} time={row['time_s']:.3f} unsafe_steps={row['unsafe_event_steps']}", flush=True)
        json.dump({
            "diagnostic_only": True, "rl_policy_used": False,
            "development_replay": bool(args.source_report),
            "scope": "Oracle cube yaw/position, face-aligned waypoint planning, candidate 6D steps from reset",
            "orientation_constraint": "Jaw heading plus shaft vertical component, not full shaft-axis vector",
            "grasp_offset_m": .015, "source_report": str(args.source_report) if args.source_report else None,
            "heading_relaxation_deg": 30 if args.relax_heading else 0,
            "physics_parameters_changed": False, "default_environment_changed": False,
            "scripted_successes": sum(r["success"] for r in rows), "trials": rows,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_yaw_aligned_grasp.py", "scripts/check_failed_grasp_contacts.py",
                                           "scripts/check_candidate_mission.py", "scripts/test_pick_place.py", "scripts/test_grasp.py",
                                           "edl_advanced/target_candidate.py", "edl_advanced/control_candidate.py",
                                           "edl_advanced/env.py", "edl_advanced/task.py", "configs/advanced.json"]},
        }, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
