"""Scripted single-cube pick/place diagnostics on validation seeds (not RL).

Every requested trial is reported, including unreachable poses and failures.
Default seeds start at 1000; reserved final evaluation seeds 0..9 are not used.
"""

from __future__ import annotations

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
from edl_advanced.task import TaskMonitor, supporting_face_vertices
from scripts.test_grasp import GraspDiagnostic, MODEL


def single_cube_model():
    # Delete the other task's target body before compilation; no original files
    # or dynamics parameters are changed, and no disabled falling body remains.
    spec = mujoco.MjSpec.from_file(str(MODEL))
    spec.delete(spec.body("target_cube"))
    return spec.compile()


class PickPlaceDiagnostic(GraspDiagnostic):
    def __init__(self, x, y, yaw, model):
        super().__init__(x, y, yaw, model=model)
        self.monitor = TaskMonitor()
        self.task_state = {}
        self.stages = []
        self.ik_records = []
        self.success_time = None
        self.after_step()

    def after_step(self):
        state = self.physical_state()
        robot_contact = False
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if self.cube in (a, b) and self.floor not in (a, b) and contact.dist <= 0:
                robot_contact = True
        self.task_state = self.monitor.observe(
            time_s=float(self.data.time), center=state["cube_center_base_m"],
            rotation=self.data.geom_xmat[self.cube].reshape(3, 3),
            bottom_clearance_m=state["bottom_clearance_m"],
            both_jaws_loaded=state["both_jaws_loaded"],
            floor_contact=state["cube_floor_contact"], robot_contact=robot_contact,
            gripper_released=abs(float(self.data.qpos[self.qadr[-1]]) - 0.6) <= 0.03,
        )
        if self.monitor.success and self.success_time is None:
            self.success_time = float(self.data.time)
        if self.data.time >= 30.0 - 1e-9 and not self.monitor.success:
            raise RuntimeError("physical_time_limit")

    def stage(self, q, seconds, name, require_held=False):
        result = self.move(q, seconds, name)
        result["task"] = dict(self.task_state)
        self.stages.append(result)
        if require_held and not result["end_state"]["both_jaws_loaded"]:
            raise RuntimeError(f"lost_grasp:{name}")
        if require_held and name.startswith("transport") and result["minimum_clearance_m"] < 0.001:
            raise RuntimeError(f"surface_contact_during_transport:{name}")
        return result

    def solve_point(self, target, axis_target, local, seed):
        data = self.ik_data
        # Classroom XML rounds actuator limits to fewer decimals than joints.
        # Satisfy both bounds; do not send a joint-valid but actuator-invalid target.
        joint_bounds = self.model.jnt_range[self.joints[:5]]
        actuator_bounds = self.model.actuator_ctrlrange[self.actuators[:5]]
        limits = np.column_stack((np.maximum(joint_bounds[:, 0], actuator_bounds[:, 0]),
                                  np.minimum(joint_bounds[:, 1], actuator_bounds[:, 1])))
        data.qpos[:] = self.data.qpos
        data.qpos[self.qadr[:5]] = np.clip(seed, limits[:, 0], limits[:, 1])
        jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
        for _ in range(400):
            mujoco.mj_forward(self.model, data)
            rotation = data.xmat[self.gripper_body].reshape(3, 3)
            point = data.xpos[self.gripper_body] + rotation @ local
            axis = rotation @ self.shaft_local
            pe = np.asarray(target) - point
            ae = np.asarray(axis_target) - axis
            if np.linalg.norm(pe) < 1e-5 and np.linalg.norm(ae) < 1e-4:
                break
            mujoco.mj_jac(self.model, data, jp, jr, point, self.gripper_body)
            x, y, z = axis
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            jac = np.vstack((jp[:, self.dadr[:5]], -0.08 * cross @ jr[:, self.dadr[:5]]))
            error = np.r_[pe, 0.08 * ae]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            data.qpos[self.qadr[:5]] = np.clip(
                data.qpos[self.qadr[:5]] + np.clip(delta, -0.08, 0.08), limits[:, 0], limits[:, 1],
            )
        mujoco.mj_forward(self.model, data)
        rotation = data.xmat[self.gripper_body].reshape(3, 3)
        position_error = float(np.linalg.norm(np.asarray(target) - (data.xpos[self.gripper_body] + rotation @ local)))
        axis_error = float(np.linalg.norm(np.asarray(axis_target) - rotation @ self.shaft_local))
        return data.qpos[self.qadr[:5]].copy(), position_error, axis_error

    @staticmethod
    def axis(xy, angle):
        radial = np.asarray(xy, dtype=float) / np.linalg.norm(xy)
        theta = math.radians(angle)
        return np.r_[radial * math.sin(theta), -math.cos(theta)]

    def reachable(self, target, local, seed, minimum_tilt=0):
        for angle in range(minimum_tilt, 71, 10):
            axis = self.axis(np.asarray(target)[:2], angle)
            q, pe, ae = self.solve_point(target, axis, local, seed)
            if pe <= 0.002 and ae <= 0.03:
                self.ik_records.append({"target_base_m": np.asarray(target).tolist(), "tilt_deg": angle, "position_error_m": pe, "axis_error_norm": ae})
                return q, angle, axis
        raise RuntimeError(f"unreachable_pose:{np.asarray(target).tolist()}")

    def run_pick_place(self, x, y, yaw):
        radial = np.array([x, y]) / np.linalg.norm([x, y])
        # Place the fixed finger outside the cube's radial projected footprint.
        relative_yaw = yaw - math.atan2(y, x)
        offset = 0.0125 * (abs(math.cos(relative_yaw)) + abs(math.sin(relative_yaw))) + 0.0025
        grasp_xy = np.array([x, y]) - offset * radial
        seed = np.array([math.atan2(y, x), .56668, -.31017, 1.2339, .02107])
        local_site = self.model.site_pos[self.eef].copy()
        for tilt in range(0, 71, 10):
            axis = self.axis(grasp_xy, tilt)
            low, le, la = self.solve_point(np.r_[grasp_xy, .014], axis, local_site, seed)
            high, he, ha = self.solve_point(np.r_[grasp_xy, .05], axis, local_site, low)
            if max(le, he) <= .002 and max(la, ha) <= .03:
                break
        else:
            raise RuntimeError("unreachable_grasp_approach")
        self.ik_records.append({"grasp_tilt_deg": tilt, "position_errors_m": [le, he], "axis_errors_norm": [la, ha]})
        self.stage(np.r_[high, .6], 1., "approach")
        self.stage(np.r_[low, .6], 1., "descend")
        self.stage(np.r_[low, .08], 1., "close", require_held=True)
        self.stage(np.r_[high, .08], 1.5, "lift", require_held=True)
        self.stage(np.r_[high, .08], 1., "hold_lift", require_held=True)
        if not self.monitor.lifted:
            raise RuntimeError("cube_not_lifted")
        self.stage(np.r_[self.data.ctrl[self.actuators[:5]], 0.0], .6, "tighten_in_air", require_held=True)
        rotation = self.data.xmat[self.gripper_body].reshape(3, 3)
        # A predicted tool point used only for IK. It applies no attachment force.
        local_cube = rotation.T @ (self.data.geom_xpos[self.cube] - self.data.xpos[self.gripper_body])
        start_xy = self.data.geom_xpos[self.cube, :2].copy()
        destination = np.array([.386, 0.])
        # Slight near-side bias allows for the measured forward slide on release.
        count = max(5, math.ceil(np.linalg.norm(destination - start_xy) / .02))
        q = self.data.qpos[self.qadr[:5]].copy()
        for index in range(1, count + 1):
            xy = start_xy + (destination - start_xy) * (index / count)
            q, tilt, axis = self.reachable(np.r_[xy, .048], local_cube, q, tilt)
            self.stage(np.r_[q, 0.0], .8, f"transport_{index}", require_held=True)
        for height in (.035, .023):
            q, pe, ae = self.solve_point(np.r_[destination, height], axis, local_cube, q)
            if pe > .002 or ae > .03:
                raise RuntimeError("unreachable_lowering_pose")
            self.stage(np.r_[q, 0.0], .6, f"lower_{height}", require_held=True)
        self.stage(np.r_[q, .6], 1., "release")
        retract, _, _ = self.reachable(np.array([.36, 0., .09]), local_cube, q, tilt)
        self.stage(np.r_[retract, .6], 1., "retract")
        self.stage(np.r_[retract, .6], 2.2, "placement_hold")
        return self.monitor.success


def run_trial(model, seed, pose):
    x, y, yaw = map(float, pose)
    report = {
        "seed": seed, "initial_pose": {"x_m": x, "y_m": y, "yaw_rad": yaw},
        "status": "scripted_pick_place_failed", "rl_policy_used": False,
        "physical_conditions_met": False, "final_submission_evaluation": False,
        "cube_pose_writes_after_reset": 0, "attachment_added": False,
    }
    diagnostic = None
    try:
        diagnostic = PickPlaceDiagnostic(x, y, yaw, model)
        if diagnostic.run_pick_place(x, y, yaw):
            report.update(status="scripted_pick_place_passed", physical_conditions_met=True)
        else:
            report["termination_reason"] = "placement_conditions_not_met"
    except (ValueError, RuntimeError, OSError) as error:
        report["termination_reason"] = str(error)
    if diagnostic is not None:
        report.update(
            simulation_time_s=float(diagnostic.data.time), success_time_s=diagnostic.success_time,
            reset=diagnostic.reset_record, stages=diagnostic.stages,
            ik=diagnostic.ik_records, task=diagnostic.task_state,
            final_state=diagnostic.physical_state(),
            final_supporting_face_vertices_m=supporting_face_vertices(
                diagnostic.data.geom_xpos[diagnostic.cube],
                diagnostic.data.geom_xmat[diagnostic.cube].reshape(3, 3),
            ).tolist(),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--central", action="store_true", help="One fixed (0.300,0), yaw-zero diagnostic")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/checks/pick_place_validation.json")
    args = parser.parse_args()
    if not 1 <= args.episodes <= 100:
        parser.error("--episodes must be 1..100")
    if args.seed_start < 10:
        parser.error("Use validation seeds >=10; seeds 0..9 are reserved for final policy evaluation")
    model = single_cube_model()
    code_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__).resolve(), ROOT / "scripts/test_grasp.py", ROOT / "edl_advanced/task.py"]
    }
    results = []
    count = 1 if args.central else args.episodes
    for index in range(count):
        seed = args.seed_start + index
        rng = np.random.default_rng(seed)
        pose = [.3, 0., 0.] if args.central else [rng.uniform(.270, .330), rng.uniform(-.060, .060), rng.uniform(-math.pi, math.pi)]
        print(f"TRIAL {index + 1}/{count} seed={seed} pose={pose}", flush=True)
        report = run_trial(model, seed, pose)
        results.append(report)
        summary = {
            "diagnostic_only": True, "rl_policy_used": False,
            "controller_version": "scripted_validation_v2_actuator_bounds",
            "source_sha256": code_hashes,
            "single_cube": True, "model_source": str(MODEL.relative_to(ROOT)),
            "source_dynamics_unchanged": True, "seed_start": args.seed_start,
            "mode": "central" if args.central else "random_validation",
            "requested_trials": count, "completed_trials": len(results),
            "scripted_physical_successes": sum(r["physical_conditions_met"] for r in results),
            "trials": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"RESULT seed={seed}: {report['status']} reason={report.get('termination_reason', '')}", flush=True)
    print(f"SCRIPTED PHYSICAL DIAGNOSTIC: {summary['scripted_physical_successes']}/{count}; {args.output}", flush=True)
    return 0 if summary["scripted_physical_successes"] == count else 1


if __name__ == "__main__":
    raise SystemExit(main())
