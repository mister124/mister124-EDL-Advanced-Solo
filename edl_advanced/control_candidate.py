"""Opt-in control experiment, NOT the environment used by existing runs.

Reuses the classroom three-arm-joint damped Jacobian IK structure. Joint-step
bounds are part of the solve; the final six-joint command is checked with FK.
The interface signature differs from AdvancedEnv to reject old policy reuse.
No train/evaluate entry point selects this candidate automatically.
"""

import mujoco
import numpy as np

from .env import AdvancedEnv

CANDIDATE_VERSION = "bounded_ik_post_fk_candidate_v1"


class BoundedControlCandidate(AdvancedEnv):
    def interface_spec(self):
        spec = super().interface_spec()
        spec["control_candidate"] = CANDIDATE_VERSION
        return spec

    def _solve_arm(self, xyz, wrist, grip, seed):
        current = self.data.qpos[self.qadr[:3]]
        radius = self.control["max_arm_delta_rad"]
        low = np.maximum(self.bounds[:3, 0], current - radius)
        high = np.minimum(self.bounds[:3, 1], current + radius)
        if np.any(low > high):
            raise RuntimeError("Actual joints are too far outside configured limits")
        data = self.ik_data
        data.qpos[:] = self.data.qpos
        data.qvel[:] = 0.
        data.qpos[self.qadr[:3]] = np.clip(seed, low, high)
        data.qpos[self.qadr[3:5]] = wrist
        data.qpos[self.qadr[-1]] = grip
        jac = np.zeros((3, self.model.nv))
        for _ in range(self.control["ik_iterations"]):
            mujoco.mj_forward(self.model, data)
            error = xyz - data.site_xpos[self.eef]
            if np.linalg.norm(error) < 1e-5:
                break
            mujoco.mj_jacSite(self.model, data, jac, None, self.eef)
            reduced = jac[:, self.dadr[:3]]
            delta = reduced.T @ np.linalg.solve(reduced @ reduced.T + 1e-6 * np.eye(3), error)
            data.qpos[self.qadr[:3]] = np.clip(
                data.qpos[self.qadr[:3]] + np.clip(delta, -.08, .08), low, high)
        mujoco.mj_forward(self.model, data)
        return data.qpos[self.qadr[:3]].copy(), float(np.linalg.norm(xyz - data.site_xpos[self.eef]))

    def _command_fk_error(self, command, target):
        self.ik_data.qpos[:] = self.data.qpos
        self.ik_data.qpos[self.qadr] = command
        mujoco.mj_forward(self.model, self.ik_data)
        return float(np.linalg.norm(target - self.ik_data.site_xpos[self.eef]))

    def _command(self, action):
        current = self.data.qpos[self.qadr].copy()
        eef = self.data.site_xpos[self.eef].copy()
        position = np.clip(eef + action[:3] * self.control["position_scale_m"],
                           self.control["eef_low_m"], self.control["eef_high_m"])
        grip_low, grip_high = self.control["gripper_range_rad"]
        grip = float(np.clip(grip_low + (action[-1] + 1.) * .5 * (grip_high - grip_low),
                             self.bounds[-1, 0], self.bounds[-1, 1]))
        self.ik_rejected = True
        self.last_ik_error = float("inf")
        self.accepted_scale = 0.
        self.accepted_target = None
        for scale in (1., .5, .25, .125):
            target = eef + scale * (position - eef)
            wrist = np.clip(current[3:5] + scale * action[3:5] * self.control["wrist_scale_rad"],
                            self.bounds[3:5, 0], self.bounds[3:5, 1])
            arm, _ = self._solve_arm(target, wrist, grip, current[:3])
            radius = self.control["max_arm_delta_rad"]
            arm = np.clip(arm, current[:3] - radius, current[:3] + radius)
            command = np.clip(np.r_[arm, wrist, grip], self.bounds[:, 0], self.bounds[:, 1])
            error = self._command_fk_error(command, target)
            self.last_ik_error = min(self.last_ik_error, error)
            if error <= self.control["ik_max_error_m"]:
                self.last_ik_error = error
                self.ik_rejected = False
                self.accepted_scale = scale
                self.accepted_target = target.copy()
                return command
        # Hold measured arm/wrist positions; do not retain a distant previous
        # actuator target. Gripper remains independently controlled.
        command = np.clip(current, self.bounds[:, 0], self.bounds[:, 1])
        command[-1] = grip
        return command
