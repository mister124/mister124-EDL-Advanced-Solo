"""Single-cube Gymnasium task with physical success monitoring.

The observation uses simulator object state. This interface is a simulation
prototype, not a verified real-camera/ROS contract.
"""

from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from . import observation
from .reward import compute
from .task import TaskMonitor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/advanced.json"
ENVIRONMENT_VERSION = "advanced_state26_action6_v2"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ACTION_NAMES = ("delta_x", "delta_y", "delta_z", "delta_wrist_flex", "delta_wrist_roll", "gripper_absolute")
INITIAL = np.array([0., -.767110505, 1.51528516, 0., 0., .6])


def load_config(path=None):
    config = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    if config["environment_version"] != ENVIRONMENT_VERSION:
        raise ValueError("Unsupported environment version")
    return config


@lru_cache(maxsize=1)
def classroom_single_cube_model():
    source = ROOT / "starter/week12/models/push_scene.xml"
    spec = mujoco.MjSpec.from_file(str(source))
    spec.delete(spec.body("target_cube"))
    return spec.compile()


class AdvancedEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, config=None, reward_variant="baseline", render_mode=None):
        super().__init__()
        if reward_variant not in ("baseline", "improved"):
            raise ValueError("reward_variant must be baseline or improved")
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Only rgb_array rendering is supported")
        self.config = copy.deepcopy(config if config is not None else load_config())
        if self.config["environment_version"] != ENVIRONMENT_VERSION:
            raise ValueError("Unsupported environment version")
        self.control = self.config["control"]
        self.reward_variant = reward_variant
        self.render_mode = render_mode
        self.model = classroom_single_cube_model()
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.joint_ids = np.array([self._id(mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS])
        self.qadr = self.model.jnt_qposadr[self.joint_ids]
        self.dadr = self.model.jnt_dofadr[self.joint_ids]
        self.actuators = np.array([self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
        joint_bounds = self.model.jnt_range[self.joint_ids]
        ctrl_bounds = self.model.actuator_ctrlrange[self.actuators]
        self.bounds = np.column_stack((np.maximum(joint_bounds[:, 0], ctrl_bounds[:, 0]), np.minimum(joint_bounds[:, 1], ctrl_bounds[:, 1])))
        self.eef = self._id(mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.tip = self._id(mujoco.mjtObj.mjOBJ_SITE, "moving_fingertip")
        self.base = self._id(mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        self.cube = self._id(mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        self.floor = self._id(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        cube_joint = self._id(mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self.cube_qadr = int(self.model.jnt_qposadr[cube_joint])
        root = int(self.model.jnt_bodyid[self.joint_ids[0]])
        while int(self.model.body_parentid[root]) != 0:
            root = int(self.model.body_parentid[root])
        robot_bodies = set()
        for body in range(1, self.model.nbody):
            ancestor = body
            while ancestor and ancestor != root:
                ancestor = int(self.model.body_parentid[ancestor])
            if ancestor == root:
                robot_bodies.add(body)
        self.robot_geoms = {i for i in range(self.model.ngeom) if int(self.model.geom_bodyid[i]) in robot_bodies}
        self.fixed = set(); self.moving = set()
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if name.startswith("fixed_jaw_collision"):
                self.fixed.add(i)
            if name.startswith("moving_jaw_collision"):
                self.moving.add(i)
        if not self.fixed or not self.moving:
            raise ValueError("Jaw collision groups missing")
        if not isinstance(self.control["frame_skip"], int) or self.control["frame_skip"] < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.max_physics_steps = round(30. / self.model.opt.timestep)
        if not np.isclose(self.max_physics_steps * self.model.opt.timestep, 30.):
            raise ValueError("Model timestep must divide the 30-second horizon")
        low = np.array(self.control["eef_low_m"]); high = np.array(self.control["eef_high_m"])
        if low.shape != (3,) or high.shape != (3,) or not np.all(low < high):
            raise ValueError("Invalid EEF workspace")
        self.action_space = spaces.Box(-1., 1., shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(-1., 1., shape=(observation.SIZE,), dtype=np.float32)
        self.previous_action = np.zeros(6, dtype=np.float32)
        self.renderer = None
        self._done = True
        self.last_ik_error = 0.
        self.ik_rejected = False
        self.physics_steps = 0
        self.monitor = TaskMonitor()
        self.task_state = {}
        self.initial_pose = None

    def _id(self, kind, name):
        index = int(mujoco.mj_name2id(self.model, kind, name))
        if index < 0:
            raise ValueError(f"Missing model object: {name}")
        return index

    def interface_spec(self):
        return {
            "environment_version": ENVIRONMENT_VERSION,
            "observation_version": observation.OBSERVATION_VERSION,
            "observation_groups": observation.GROUPS,
            "observation_shape": [observation.SIZE], "action_shape": [6],
            "actions": ACTION_NAMES, "joint_order": JOINTS,
            "control": self.control, "coordinate_frame": "base_link",
            "position_unit": "m", "angle_unit": "rad", "simulation_state_observation": True,
        }

    @property
    def interface_signature(self):
        return hashlib.sha256(json.dumps(self.interface_spec(), sort_keys=True).encode()).hexdigest()

    def _state(self):
        rotation = self.data.geom_xmat[self.cube].reshape(3, 3).copy()
        cube = self.data.geom_xpos[self.cube].copy()
        surface = float(self.data.geom_xpos[self.floor, 2] + self.model.geom_size[self.floor, 2])
        clearance = float(cube[2] - np.abs(rotation[2]) @ self.model.geom_size[self.cube] - surface)
        jaw_direction = self.data.site_xpos[self.tip] - self.data.site_xpos[self.eef]
        gripper_yaw = float(np.arctan2(jaw_direction[1], jaw_direction[0]))
        fforce = mforce = 0.
        floor_contact = robot_contact = unsafe = False
        wrench = np.zeros(6)
        for index, contact in enumerate(self.data.contact):
            a, b = int(contact.geom1), int(contact.geom2)
            if self.cube in (a, b):
                other = b if a == self.cube else a
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                normal = max(0., float(wrench[0]))
                if other in self.fixed: fforce += normal
                if other in self.moving: mforce += normal
                if other == self.floor and contact.dist <= 0: floor_contact = True
                if other in self.robot_geoms and contact.dist <= 0:
                    robot_contact = True
                    unsafe |= other not in self.fixed | self.moving
            if self.floor in (a, b) and (a in self.robot_geoms or b in self.robot_geoms) and contact.dist < -.001:
                unsafe = True
        return {
            "time_s": float(self.data.time), "joint_positions": self.data.qpos[self.qadr].copy(),
            "eef_xyz": self.data.site_xpos[self.eef].copy(), "cube_xyz": cube, "cube_rotation": rotation,
            "gripper_yaw_rad": gripper_yaw,
            "clearance_m": clearance, "floor_contact": floor_contact, "robot_contact": robot_contact,
            "both_jaws_loaded": fforce > 1e-5 and mforce > 1e-5,
            "fixed_jaw_force_n": fforce, "moving_jaw_force_n": mforce,
            "unsafe_collision": bool(unsafe), "ik_rejected": self.ik_rejected,
            "lifted_history": self.monitor.lifted,
            "placement_candidate": bool(self.task_state.get("placement_candidate", False)),
        }

    def _observe_task(self, state):
        self.task_state = self.monitor.observe(
            time_s=state["time_s"], center=state["cube_xyz"], rotation=state["cube_rotation"],
            bottom_clearance_m=state["clearance_m"], both_jaws_loaded=state["both_jaws_loaded"],
            floor_contact=state["floor_contact"], robot_contact=state["robot_contact"],
            gripper_released=abs(float(state["joint_positions"][-1]) - .6) <= .03,
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "cube_pose" in options:
            pose = np.asarray(options["cube_pose"], dtype=float)
        else:
            pose = np.array([self.np_random.uniform(.270, .330), self.np_random.uniform(-.060, .060), self.np_random.uniform(-np.pi, np.pi)])
        if pose.shape != (3,) or not np.all(np.isfinite(pose)) or not (.270 <= pose[0] <= .330 and -.060 <= pose[1] <= .060 and -np.pi <= pose[2] <= np.pi):
            raise ValueError("cube_pose must be finite [x,y,yaw] in the specified starting range")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = INITIAL
        self.data.ctrl[self.actuators] = INITIAL
        mujoco.mj_forward(self.model, self.data)
        if not np.allclose(self.data.site_xpos[self.base], 0.) or not np.allclose(self.data.site_xmat[self.base].reshape(3, 3), np.eye(3)):
            raise ValueError("Review the model frame: this prototype expects base_link at world identity")
        surface = float(self.data.geom_xpos[self.floor, 2] + self.model.geom_size[self.floor, 2])
        x, y, yaw = pose
        self.data.qpos[self.cube_qadr:self.cube_qadr + 7] = [x, y, surface + .0125 + .0005, np.cos(yaw / 2), 0., 0., np.sin(yaw / 2)]
        mujoco.mj_forward(self.model, self.data)
        self.monitor = TaskMonitor(); self.task_state = {}
        self.physics_steps = 0; self.previous_action[:] = 0.
        self.ik_rejected = False; self.last_ik_error = 0.; self._done = False
        self.initial_pose = pose.tolist()
        state = self._state()
        if state["robot_contact"]:
            raise RuntimeError("Invalid reset: robot is touching the cube")
        self._observe_task(state)
        state = self._state()
        return observation.build(state, self.bounds, self.control, self.previous_action), self._info(state, "", {})

    def _solve_arm(self, xyz, wrist, grip, seed):
        data = self.ik_data
        data.qpos[:] = self.data.qpos
        data.qpos[self.qadr[:3]] = np.clip(seed, self.bounds[:3, 0], self.bounds[:3, 1])
        data.qpos[self.qadr[3:5]] = wrist
        data.qpos[self.qadr[-1]] = grip
        jp = np.zeros((3, self.model.nv))
        for _ in range(self.control["ik_iterations"]):
            mujoco.mj_forward(self.model, data)
            error = xyz - data.site_xpos[self.eef]
            if np.linalg.norm(error) < 1e-5: break
            mujoco.mj_jacSite(self.model, data, jp, None, self.eef)
            jac = jp[:, self.dadr[:3]]
            delta = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(3), error)
            data.qpos[self.qadr[:3]] = np.clip(data.qpos[self.qadr[:3]] + np.clip(delta, -.08, .08), self.bounds[:3, 0], self.bounds[:3, 1])
        mujoco.mj_forward(self.model, data)
        return data.qpos[self.qadr[:3]].copy(), float(np.linalg.norm(xyz - data.site_xpos[self.eef]))

    def _command(self, action):
        current = self.data.qpos[self.qadr].copy()
        eef = self.data.site_xpos[self.eef].copy()
        position = np.clip(eef + action[:3] * self.control["position_scale_m"], self.control["eef_low_m"], self.control["eef_high_m"])
        grip_low, grip_high = self.control["gripper_range_rad"]
        grip = float(np.clip(grip_low + (action[-1] + 1.) * .5 * (grip_high - grip_low), self.bounds[-1, 0], self.bounds[-1, 1]))
        self.ik_rejected = True; self.last_ik_error = float("inf")
        for scale in (1., .5, .25):
            wrist = np.clip(current[3:5] + scale * action[3:5] * self.control["wrist_scale_rad"], self.bounds[3:5, 0], self.bounds[3:5, 1])
            arm, error = self._solve_arm(eef + scale * (position - eef), wrist, grip, current[:3])
            self.last_ik_error = min(self.last_ik_error, error)
            if error <= self.control["ik_max_error_m"]:
                delta = self.control["max_arm_delta_rad"]
                arm = np.clip(arm, current[:3] - delta, current[:3] + delta)
                self.ik_rejected = False
                return np.clip(np.r_[arm, wrist, grip], self.bounds[:, 0], self.bounds[:, 1])
        command = self.data.ctrl[self.actuators].copy()
        command[-1] = grip
        return command

    def _info(self, state, reason, terms):
        return {
            "is_success": bool(self.monitor.success), "is_failure": bool(reason and reason != "success"),
            "termination_reason": reason, "elapsed_s": state["time_s"],
            "initial_cube_pose": list(self.initial_pose), "cube_xyz": state["cube_xyz"].tolist(),
            "grasped": self.monitor.grasped, "lifted": self.monitor.lifted,
            "placement_candidate": self.task_state.get("placement_candidate", False),
            "hold_elapsed_s": self.monitor.hold_elapsed_s,
            "ik_rejected": self.ik_rejected, "ik_error_m": self.last_ik_error,
            "reward_terms": terms, "environment_version": ENVIRONMENT_VERSION,
            "reward_variant": self.reward_variant, "simulation_state_observation": True,
        }

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset before step or after episode termination")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (6,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must be a finite vector with shape (6,)")
        action = np.clip(action, -1., 1.)
        before = self._state()
        command = self._command(action)
        start = self.data.ctrl[self.actuators].copy()
        reason = ""
        for substep in range(self.control["frame_skip"]):
            self.data.ctrl[self.actuators] = start + (command - start) * ((substep + 1) / self.control["frame_skip"])
            mujoco.mj_step(self.model, self.data)
            mujoco.mj_forward(self.model, self.data)
            self.physics_steps += 1
            if not np.all(np.isfinite(self.data.qpos)) or not np.all(np.isfinite(self.data.qvel)) or np.any(self.data.warning.number):
                raise RuntimeError("Invalid MuJoCo state or solver warning; abort this run")
            state = self._state()
            self._observe_task(state)
            xyz = state["cube_xyz"]
            if xyz[0] < .10 or xyz[0] > .46 or abs(xyz[1]) > .18:
                reason = "cube_outside_workspace"
            elif state["clearance_m"] < -.02 or xyz[2] > .25:
                reason = "cube_invalid_height"
            elif self.monitor.lifted and state["floor_contact"] and not state["both_jaws_loaded"] and not self.task_state["entire_supporting_face_in_goal"]:
                reason = "dropped_outside_goal"
            if reason or self.monitor.success or self.physics_steps >= self.max_physics_steps:
                break
        state = self._state()
        success = self.monitor.success
        # Failure takes precedence if an invalid physical state coincides with success.
        if reason: success = False; self.monitor.success = False
        # The deadline is part of this finite-horizon task, not an external
        # rollout cutoff. SAC must not bootstrap beyond the 30-second deadline.
        deadline = self.physics_steps >= self.max_physics_steps
        terminated = bool(success or reason or deadline)
        truncated = False
        if success: reason = "success"
        elif deadline and not reason: reason = "time_limit"
        reward, terms = compute(before, state, action, variant=self.reward_variant,
                                gamma=self.config["training"]["gamma"], config=self.config["reward"],
                                terminated=terminated, success=success, failure=terminated and not success)
        self.previous_action = action.copy(); self._done = terminated or truncated
        info = self._info(state, reason, terms)
        if success: info["is_failure"] = False
        return observation.build(state, self.bounds, self.control, self.previous_action), reward, terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array": return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, width=640, height=480)
        self.renderer.update_scene(self.data, camera="top_view")
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close(); self.renderer = None
