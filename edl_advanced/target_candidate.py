"""Opt-in world-target accumulation candidate; never selected by training.

The anchor advances only after an accepted environment step. Command previews
do not integrate twice. A tracking-lead gate pauses new XYZ increments when
the previous anchor is more than 12mm from the measured EEF. Rejected solves
do not accumulate requests. Stored anchor state is not in the existing 26D
observation, so policy/observation compatibility still requires review.
"""

import numpy as np

from .control_candidate import BoundedControlCandidate


class WorldTargetCandidate(BoundedControlCandidate):
    max_target_lead_m = .012

    def __init__(self, **kwargs):
        self.target_anchor = None
        self._pending_target = None
        self.target_lead_limited = False
        self.lead_limited_steps = 0
        super().__init__(**kwargs)

    def interface_spec(self):
        spec = super().interface_spec()
        spec["control_candidate"] = "bounded_world_target_candidate_v1"
        spec["world_target"] = {"max_lead_m": self.max_target_lead_m,
                                "commit": "accepted_step_only", "anchor_in_observation": False}
        return spec

    def reset_target_anchor(self):
        """Initialize after reset or an explicit diagnostic snapshot restore."""
        self.target_anchor = self.data.site_xpos[self.eef].copy()
        self._pending_target = None

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.reset_target_anchor()
        self.lead_limited_steps = 0
        self.target_lead_limited = False
        return result

    def _command(self, action):
        current = self.data.qpos[self.qadr].copy()
        eef = self.data.site_xpos[self.eef].copy()
        if self.target_anchor is None:
            raise RuntimeError("Reset target anchor before requesting a command")
        self.target_lead_limited = bool(np.linalg.norm(self.target_anchor - eef) > self.max_target_lead_m)
        increment = np.zeros(3) if self.target_lead_limited else action[:3] * self.control["position_scale_m"]
        position = np.clip(self.target_anchor + increment,
                           self.control["eef_low_m"], self.control["eef_high_m"])
        lo, hi = self.control["gripper_range_rad"]
        grip = float(np.clip(lo + (action[-1] + 1.) * .5 * (hi - lo), *self.bounds[-1]))
        self.ik_rejected, self.last_ik_error = True, float("inf")
        self.accepted_scale, self.accepted_target = 0., None
        self._pending_target = None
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
                self.ik_rejected, self.last_ik_error = False, error
                self.accepted_scale, self.accepted_target = scale, target.copy()
                self._pending_target = target.copy()
                return command
        command = np.clip(current, self.bounds[:, 0], self.bounds[:, 1])
        command[-1] = grip
        return command

    def step(self, action):
        self._pending_target = None
        self.target_lead_limited = False
        result = super().step(action)
        if self._pending_target is not None:
            self.target_anchor = self._pending_target.copy()
        self.lead_limited_steps += int(self.target_lead_limited)
        result[-1]["world_target_anchor_m"] = self.target_anchor.tolist()
        result[-1]["target_lead_limited"] = self.target_lead_limited
        return result
