"""Physical goal geometry and time/history checks for Advanced diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


GOAL_XY = np.array([0.390, 0.000], dtype=np.float64)
GOAL_HALF = 0.025
CUBE_HALF = 0.0125
TIME_LIMIT = 30.0
HOLD_SECONDS = 2.0


def supporting_face_vertices(center, rotation, half_size=CUBE_HALF) -> np.ndarray:
    """Four vertices of the cube face most directly facing the work surface.

    This handles a cube resting on any of its six faces, including a cube which
    turned over during release. The caller separately verifies surface contact.
    """
    center = np.asarray(center, dtype=np.float64)
    rotation = np.asarray(rotation, dtype=np.float64)
    if center.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("Expected center (3,) and rotation (3,3)")
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(rotation)):
        raise ValueError("Cube pose must be finite")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
        raise ValueError("Expected a proper rotation matrix")
    if not math.isfinite(half_size) or half_size <= 0:
        raise ValueError("Cube half size must be positive and finite")
    normal_axis = int(np.argmax(np.abs(rotation[2])))
    sign = -1.0 if rotation[2, normal_axis] >= 0 else 1.0
    other = [index for index in range(3) if index != normal_axis]
    vertices = []
    for a in (-1.0, 1.0):
        for b in (-1.0, 1.0):
            local = np.zeros(3)
            local[normal_axis] = sign * half_size
            local[other] = np.array([a, b]) * half_size
            vertices.append(center + rotation @ local)
    return np.asarray(vertices)


def entire_supporting_face_in_goal(center, rotation) -> bool:
    vertices = supporting_face_vertices(center, rotation)
    # Only floating-point roundoff is tolerated; the 50-mm goal is not expanded.
    return bool(np.all(np.abs(vertices[:, :2] - GOAL_XY) <= GOAL_HALF + 1e-12))


@dataclass
class TaskMonitor:
    """Per-episode monitor; use a new instance at each reset.

    Contact, gripper state, and clearance must come from actual physics.
    The 1-mm clearance and 5-degree resting-face tolerance are numerical
    diagnostic choices, not additional official task requirements.
    """

    lift_clearance_m: float = 0.001
    face_tilt_tolerance_rad: float = math.radians(5)
    grasped: bool = False
    lifted: bool = False
    success: bool = False
    valid_since_s: float | None = None
    last_time_s: float = field(default=-math.inf)
    hold_elapsed_s: float = 0.0

    def observe(self, *, time_s: float, center, rotation,
                bottom_clearance_m: float, both_jaws_loaded: bool,
                floor_contact: bool, robot_contact: bool,
                gripper_released: bool) -> dict:
        if not math.isfinite(time_s) or time_s < 0 or time_s < self.last_time_s:
            raise ValueError("Physical time must be finite, nonnegative and monotonic")
        if not math.isfinite(bottom_clearance_m):
            raise ValueError("Cube clearance must be finite")
        self.last_time_s = time_s
        rotation = np.asarray(rotation, dtype=np.float64)
        inside = entire_supporting_face_in_goal(center, rotation)
        # A placed cube must be supported by a substantially horizontal face.
        face_up = float(np.max(np.abs(rotation[2])))
        resting_face = face_up >= math.cos(self.face_tilt_tolerance_rad)
        within_time = time_s <= TIME_LIMIT + 1e-9
        if within_time:
            self.grasped |= bool(both_jaws_loaded)
            self.lifted |= bool(self.grasped and both_jaws_loaded and not floor_contact and bottom_clearance_m >= self.lift_clearance_m)
        candidate = bool(self.grasped and self.lifted and inside and resting_face
                         and floor_contact and not robot_contact and gripper_released)
        if candidate and within_time:
            if self.valid_since_s is None:
                self.valid_since_s = time_s
            self.hold_elapsed_s = time_s - self.valid_since_s
            self.success |= self.hold_elapsed_s >= HOLD_SECONDS - 1e-9
        else:
            self.valid_since_s = None
            self.hold_elapsed_s = 0.0
        return {
            "grasped_history": self.grasped,
            "lifted_history": self.lifted,
            "entire_supporting_face_in_goal": inside,
            "resting_face": resting_face,
            "placement_candidate": candidate and within_time,
            "hold_elapsed_s": self.hold_elapsed_s,
            "success": self.success,
            "time_limit_reached": time_s >= TIME_LIMIT - 1e-9,
        }
