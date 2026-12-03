"""Offline replay of external records against the simulation prototype.

No ROS, serial, policy loading, clock synchronization, or actuator output.
Cube XYZ/yaw must already be estimated in base_link. Pixel-only detections
are deliberately insufficient. IK previews use the opt-in bounded candidate,
not the default training controller or a verified hardware driver.
"""

import math

import mujoco
import numpy as np

from . import observation
from .env import AdvancedEnv, JOINTS


def vector(value, size, label):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: expected {size} finite numbers") from exc
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label}: expected {size} finite numbers")
    return result


def scalar(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label}: expected a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: expected a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label}: expected a finite number")
    return result


def ordered_joint_positions(message):
    """Resolve a complete named JointState-like record; never assume order."""
    if message.get("angle_unit") != "rad":
        raise ValueError("joint_state.angle_unit must be rad")
    names = message.get("name")
    if (not isinstance(names, list) or len(names) != 6
            or any(not isinstance(name, str) for name in names)
            or len(set(names)) != 6 or set(names) != set(JOINTS)):
        raise ValueError("joint_state.name must contain each of the six joints once")
    values = vector(message.get("position"), 6, "joint_state.position")
    positions = dict(zip(names, values))
    return np.array([positions[name] for name in JOINTS])


class ContractReplay:
    """Recompute FK/observations from complete external snapshots.

    max_age_s is an explicit offline input gate, not a measured sensor rate or
    the driver's command timeout. now_s and both stamp_s must share one clock.
    Each snapshot supplies previous_action; this class does not integrate it.
    """

    def __init__(self, *, max_age_s=.25):
        self.max_age_s = scalar(max_age_s, "max_age_s")
        if self.max_age_s <= 0:
            raise ValueError("max_age_s must be positive")
        self.env = AdvancedEnv()

    def close(self):
        self.env.close()

    def _age(self, record, now, label):
        age = now - scalar(record.get("stamp_s"), f"{label}.stamp_s")
        if age < 0 or age > self.max_age_s:
            raise ValueError(f"{label}: stale or future timestamp")
        return age

    def inspect(self, snapshot, *, candidate_ik=False):
        now = scalar(snapshot.get("now_s"), "now_s")
        elapsed = scalar(snapshot.get("elapsed_s"), "elapsed_s")
        if not 0 <= elapsed < 30:
            raise ValueError("elapsed_s must be in [0, 30); trial has a 30s deadline")
        joints, cube = snapshot.get("joint_state"), snapshot.get("cube")
        if not isinstance(joints, dict) or not isinstance(cube, dict):
            raise ValueError("joint_state and cube records are required")
        joint_age = self._age(joints, now, "joint_state")
        cube_age = self._age(cube, now, "cube")
        q = ordered_joint_positions(joints)
        if np.any(q < self.env.bounds[:, 0]) or np.any(q > self.env.bounds[:, 1]):
            raise ValueError("measured joint position outside simulation joint limits")
        if cube.get("detected") is not True:
            raise ValueError("cube must be detected; do not reuse its last pixel")
        if (cube.get("frame_id") != "base_link" or cube.get("position_unit") != "m"
                or cube.get("angle_unit") != "rad"):
            raise ValueError("cube must use base_link, m, rad; pixels are not XYZ")
        xyz = vector(cube.get("xyz_m"), 3, "cube.xyz_m")
        if not (.10 <= xyz[0] <= .46 and abs(xyz[1]) <= .18 and -.03 <= xyz[2] <= .25):
            raise ValueError("cube.xyz_m outside task workspace")
        yaw = scalar(cube.get("yaw_rad"), "cube.yaw_rad")
        previous = vector(snapshot.get("previous_action"), 6, "previous_action")
        action = vector(snapshot.get("action"), 6, "action")
        if np.any(np.abs(previous) > 1) or np.any(np.abs(action) > 1):
            raise ValueError("action and previous_action must be in [-1, 1]")

        # A fresh model state per inspection prevents previous replay leakage.
        mujoco.mj_resetData(self.env.model, self.env.data)
        self.env.data.qpos[self.env.qadr] = q
        mujoco.mj_forward(self.env.model, self.env.data)
        eef = self.env.data.site_xpos[self.env.eef].copy()
        rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                             [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
        state = {"joint_positions": q, "eef_xyz": eef, "cube_xyz": xyz,
                 "cube_rotation": rotation, "time_s": elapsed}
        obs = observation.build(state, self.env.bounds, self.env.control, previous)
        control = self.env.control
        target = np.clip(eef + action[:3] * control["position_scale_m"],
                         control["eef_low_m"], control["eef_high_m"])
        wrist = np.clip(q[3:5] + action[3:5] * control["wrist_scale_rad"],
                        self.env.bounds[3:5, 0], self.env.bounds[3:5, 1])
        lo, hi = control["gripper_range_rad"]
        grip = float(lo + (action[5] + 1.) * .5 * (hi - lo))
        result = {
            "offline_only": True, "hardware_verified": False,
            "motor_commands_sent": False, "physics_steps": 0,
            "observation_source": snapshot.get("source", "external_record_unverified"),
            "reference_interface_signature": self.env.interface_signature,
            "max_age_s": self.max_age_s,
            "ages_s": {"joint_state": joint_age, "cube": cube_age},
            "joint_order": list(JOINTS), "joint_positions_rad": q.tolist(),
            "eef_base_xyz_m": eef.tolist(), "observation": obs.tolist(),
            "observation_dtype": str(obs.dtype),
            "action_intent": {"frame_id": "base_link", "eef_target_xyz_m": target.tolist(),
                              "wrist_target_rad": wrist.tolist(),
                              "gripper_target_rad": grip},
            "note": "Action intent is not a six-joint target. Hardware calibration and driver selection remain required.",
        }
        if candidate_ik:
            result["candidate_ik"] = self._preview_candidate(q, action)
        return result

    def _preview_candidate(self, joints, action):
        from .control_candidate import BoundedControlCandidate

        candidate = BoundedControlCandidate()
        try:
            candidate.data.qpos[candidate.qadr] = joints
            mujoco.mj_forward(candidate.model, candidate.data)
            command = candidate._command(action)
            accepted = not candidate.ik_rejected
            # Rejected IK may still return a gripper target internally. It is
            # deliberately not exposed as an accepted external joint command.
            return {
                "interface_signature": candidate.interface_signature,
                "accepted": accepted, "accepted_scale": candidate.accepted_scale,
                "final_fk_error_m": (float(candidate.last_ik_error)
                                     if np.isfinite(candidate.last_ik_error) else None),
                "accepted_eef_target_xyz_m": (candidate.accepted_target.tolist()
                                             if accepted else None),
                "joint_target_preview": ({"name": list(JOINTS), "position": command.tolist(),
                                          "angle_unit": "rad", "mode": "absolute"}
                                         if accepted else None),
                "hardware_velocity_limits_applied": False,
            }
        finally:
            candidate.close()


def simulation_snapshot(seed=1203):
    """Synthetic complete input for smoke checks; never label it as camera data."""
    env = AdvancedEnv()
    try:
        env.reset(seed=seed)
        state = env._state()
        rotation = state["cube_rotation"]
        return {
            "source": "synthetic_simulator_fixture", "now_s": 100., "elapsed_s": 0.,
            "joint_state": {"name": list(JOINTS), "position": state["joint_positions"].tolist(),
                            "angle_unit": "rad", "stamp_s": 100.},
            "cube": {"xyz_m": state["cube_xyz"].tolist(),
                     "yaw_rad": float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                     "detected": True, "frame_id": "base_link", "position_unit": "m",
                     "angle_unit": "rad", "stamp_s": 100.},
            "previous_action": env.previous_action.tolist(),
            "action": [0., 0., 0., 0., 0., 1.],
        }
    finally:
        env.close()
