"""A scripted, physical grasp/lift diagnostic for the unmodified classroom model.

Uses position actuators and mesh contacts, with no welds or object pose writes
after reset. This is not an RL policy or an Advanced task evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "starter/week12/models/push_scene.xml"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
SURFACE_Z = -0.0048495945
CUBE_HALF = 0.0125


class GraspDiagnostic:
    def __init__(self, cube_x: float, cube_y: float, yaw: float, model=None):
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.joints = np.array([self.object_id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in NAMES])
        self.qadr = self.model.jnt_qposadr[self.joints]
        self.dadr = self.model.jnt_dofadr[self.joints]
        self.actuators = np.array([self.object_id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in NAMES])
        self.eef = self.object_id(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.gripper_body = self.object_id(mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.cube = self.object_id(mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        self.floor = self.object_id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.fixed = set()
        self.moving = set()
        for index in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, index) or ""
            if name.startswith("fixed_jaw_collision"):
                self.fixed.add(index)
            if name.startswith("moving_jaw_collision"):
                self.moving.add(index)
        if not self.fixed or not self.moving:
            raise ValueError("Both jaw collision mesh groups are required")
        self.shaft_local = self.model.site_pos[self.eef].copy()
        self.shaft_local /= np.linalg.norm(self.shaft_local)
        self.initial = np.array([0.0, -0.767110505, 1.51528516, 0.0, 0.0, 0.6])
        # Only reset initialization writes the robot and cube poses.
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.initial
        self.data.ctrl[self.actuators] = self.initial
        cube_joint = self.object_id(mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        address = int(self.model.jnt_qposadr[cube_joint])
        self.data.qpos[address:address + 7] = (
            cube_x, cube_y, SURFACE_Z + CUBE_HALF + 0.0005,
            math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2),
        )
        mujoco.mj_forward(self.model, self.data)
        # Check all robot-cube contact entries, not just the fingertips.
        initial_contacts = []
        for contact in self.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if self.cube in pair and self.floor not in pair:
                initial_contacts.append(list(pair))
        if initial_contacts:
            raise ValueError(f"Reset is not noncontact: {initial_contacts}")
        self.reset_record = {
            "cube_center_base_m": self.data.geom_xpos[self.cube].tolist(),
            "cube_yaw_rad": yaw,
            "robot_joint_positions_rad": self.initial.tolist(),
            "robot_cube_contact": False,
        }

    def object_id(self, kind, name: str) -> int:
        index = int(mujoco.mj_name2id(self.model, kind, name))
        if index < 0:
            raise ValueError(f"Missing model object: {name}")
        return index

    def solve_vertical(self, xyz: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict]:
        """Position + downward shaft IK on separate data, without moving physics."""
        self.ik_data.qpos[:] = self.data.qpos
        self.ik_data.qpos[self.qadr[:5]] = seed
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros_like(jp)
        for _ in range(400):
            mujoco.mj_forward(self.model, self.ik_data)
            axis = self.ik_data.xmat[self.gripper_body].reshape(3, 3) @ self.shaft_local
            pe = xyz - self.ik_data.site_xpos[self.eef]
            ae = np.array([0.0, 0.0, -1.0]) - axis
            if np.linalg.norm(pe) < 1e-5 and np.linalg.norm(ae) < 1e-4:
                break
            mujoco.mj_jacSite(self.model, self.ik_data, jp, None, self.eef)
            mujoco.mj_jacBody(self.model, self.ik_data, None, jr, self.gripper_body)
            x, y, z = axis
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            jac = np.vstack((jp[:, self.dadr[:5]], -0.08 * cross @ jr[:, self.dadr[:5]]))
            error = np.r_[pe, 0.08 * ae]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
            limits = self.model.jnt_range[self.joints[:5]]
            self.ik_data.qpos[self.qadr[:5]] = np.clip(
                self.ik_data.qpos[self.qadr[:5]] + np.clip(delta, -0.1, 0.1),
                limits[:, 0], limits[:, 1],
            )
        mujoco.mj_forward(self.model, self.ik_data)
        axis = self.ik_data.xmat[self.gripper_body].reshape(3, 3) @ self.shaft_local
        pe = float(np.linalg.norm(xyz - self.ik_data.site_xpos[self.eef]))
        ae = float(np.linalg.norm(np.array([0, 0, -1]) - axis))
        if pe > 0.002 or ae > 0.03:
            raise ValueError(f"Unreachable vertical pose {xyz.tolist()}: position={pe:.6f} m, axis={ae:.6f}")
        return self.ik_data.qpos[self.qadr[:5]].copy(), {"position_error_m": pe, "axis_error_norm": ae}

    def physical_state(self) -> dict:
        rotation = self.data.geom_xmat[self.cube].reshape(3, 3)
        # Lowest of all eight rotated cube vertices; covers tilt as well as yaw.
        minimum_z = float(self.data.geom_xpos[self.cube, 2] - np.abs(rotation[2]) @ self.model.geom_size[self.cube])
        fixed_force = moving_force = 0.0
        floor_contact = False
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.cube not in (a, b):
                continue
            other = b if a == self.cube else a
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            normal = max(0.0, float(wrench[0]))
            if other in self.fixed:
                fixed_force += normal
            if other in self.moving:
                moving_force += normal
            if other == self.floor and contact.dist <= 0:
                floor_contact = True
        return {
            "cube_center_base_m": self.data.geom_xpos[self.cube].tolist(),
            "cube_minimum_z_m": minimum_z,
            "bottom_clearance_m": minimum_z - SURFACE_Z,
            "fixed_jaw_normal_force_n": fixed_force,
            "moving_jaw_normal_force_n": moving_force,
            "both_jaws_loaded": fixed_force > 1e-5 and moving_force > 1e-5,
            "cube_floor_contact": floor_contact,
            "eef_base_m": self.data.site_xpos[self.eef].tolist(),
            "robot_joint_positions_rad": self.data.qpos[self.qadr].tolist(),
        }

    def move(self, target: np.ndarray, seconds: float, name: str) -> dict:
        if not np.all(np.isfinite(target)):
            raise ValueError("Non-finite actuator target")
        bounds = self.model.actuator_ctrlrange[self.actuators]
        if np.any(target < bounds[:, 0]) or np.any(target > bounds[:, 1]):
            raise ValueError("Actuator target outside classroom limits")
        start = self.data.ctrl[self.actuators].copy()
        steps = round(seconds / self.model.opt.timestep)
        loaded_steps = supported_lift_steps = 0
        minimum_clearance = float("inf")
        started = float(self.data.time)
        for step in range(steps):
            blend = min(1.0, (step + 1) / (steps * 0.7))
            self.data.ctrl[self.actuators] = start + blend * (target - start)
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)):
                raise RuntimeError("Non-finite simulation state")
            if np.any(self.data.warning.number):
                raise RuntimeError(f"MuJoCo warning counters: {self.data.warning.number.tolist()}")
            self.after_step()
            state = self.physical_state()
            loaded_steps += int(state["both_jaws_loaded"])
            supported = state["both_jaws_loaded"] and not state["cube_floor_contact"] and state["bottom_clearance_m"] >= 0.01
            supported_lift_steps += int(supported)
            minimum_clearance = min(minimum_clearance, state["bottom_clearance_m"])
        result = {
            "name": name,
            "start_time_s": started,
            "end_time_s": float(self.data.time),
            "physics_steps": steps,
            "actuator_targets_rad": target.tolist(),
            "both_jaws_loaded_steps": loaded_steps,
            "supported_lift_steps": supported_lift_steps,
            "minimum_clearance_m": minimum_clearance,
            "end_state": self.physical_state(),
        }
        print(f"{name}: t={self.data.time:.2f}s clearance={result['end_state']['bottom_clearance_m']:.4f}m both_jaws={result['end_state']['both_jaws_loaded']}", flush=True)
        return result

    def after_step(self) -> None:
        """Optional diagnostic observer; it must not modify physical state."""

    def run(self, x: float, y: float, close_angle: float, grasp_z: float) -> dict:
        # Offset is a diagnostic setting found on the central, yaw-zero cube.
        # It is not claimed to generalize to arbitrary positions/orientations.
        seed = np.array([-0.0007, 0.56668, -0.31017, 1.2339, 0.02107])
        low, low_error = self.solve_vertical(np.array([x - 0.015, y, grasp_z]), seed)
        high, high_error = self.solve_vertical(np.array([x - 0.015, y, 0.05]), low)
        stages = [
            self.move(np.r_[high, 0.6], 1.0, "approach"),
            self.move(np.r_[low, 0.6], 1.0, "descend"),
            self.move(np.r_[low, close_angle], 1.0, "close"),
            self.move(np.r_[high, close_angle], 1.5, "lift"),
            self.move(np.r_[high, close_angle], 1.0, "hold"),
        ]
        hold = stages[-1]
        passed = stages[2]["both_jaws_loaded_steps"] > 0 and hold["supported_lift_steps"] == hold["physics_steps"]
        return {
            "status": "grasp_lift_passed" if passed else "grasp_lift_failed",
            "diagnostic_only": True,
            "rl_policy_used": False,
            "advanced_task_success": False,
            "original_two_cube_scene_retained": True,
            "cube_pose_writes_after_reset": 0,
            "weld_or_attachment_added": False,
            "model_path": str(MODEL.relative_to(ROOT)),
            "mujoco_version": mujoco.__version__,
            "gripper_close_command_rad": close_angle,
            "grasp_eef_z_m": grasp_z,
            "reset": self.reset_record,
            "ik": {"low": low_error, "high": high_error},
            "criteria": {"minimum_clearance_m": 0.01, "hold_duration_s": 1.0, "both_jaws_have_positive_normal_force": True, "no_floor_contact_during_hold": True},
            "stages": stages,
            "simulation_time_s": float(self.data.time),
            "limitations": ["Fixed scripted diagnostic, not RL", "Transport, release and final 2-second placement are not tested", "Default result covers only cube (0.300, 0.000), yaw 0", "No real hardware tested", "Collision penetration, self-collision and path quality require further review"],
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube-x", type=float, default=0.3)
    parser.add_argument("--cube-y", type=float, default=0.0)
    parser.add_argument("--cube-yaw", type=float, default=0.0)
    parser.add_argument("--close-angle", type=float, default=0.08, help="Use 0.6 for the open-gripper negative control")
    parser.add_argument("--grasp-z", type=float, default=0.014, help="EEF height at grasp, in base_link meters")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/checks/grasp_lift.json")
    args = parser.parse_args()
    if not (0.270 <= args.cube_x <= 0.330 and -0.060 <= args.cube_y <= 0.060 and -math.pi <= args.cube_yaw <= math.pi):
        parser.error("Cube pose must be finite and within the Advanced initial range")
    if not math.isfinite(args.close_angle):
        parser.error("--close-angle must be finite")
    if not (0.0 <= args.grasp_z < 0.05):
        parser.error("--grasp-z must be finite and in [0, 0.05) m")
    report = {"status": "grasp_lift_error", "advanced_task_success": False}
    try:
        diagnostic = GraspDiagnostic(args.cube_x, args.cube_y, args.cube_yaw)
        report = diagnostic.run(args.cube_x, args.cube_y, args.close_angle, args.grasp_z)
    except (OSError, ValueError, RuntimeError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['status']}; report={args.output}", flush=True)
    return 0 if report["status"] == "grasp_lift_passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
