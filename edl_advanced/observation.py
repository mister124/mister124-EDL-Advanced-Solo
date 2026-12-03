"""Simulation-state observation prototype; hardware estimation is not implemented."""

import numpy as np

OBSERVATION_VERSION = "sim_state26_v1"
GROUPS = (
    ("joint_positions", 6), ("eef_base_xyz", 3), ("cube_base_xyz", 3),
    ("cube_minus_eef", 3), ("goal_minus_cube_xy", 2),
    ("cube_yaw_sin4_cos4", 2), ("previous_action", 6), ("elapsed_fraction", 1),
)
SIZE = sum(size for _, size in GROUPS)


def normalize(values, low, high):
    return 2.0 * (np.asarray(values) - low) / (high - low) - 1.0


def build(state, joint_bounds, control, previous_action):
    cube = state["cube_xyz"]
    rotation = state["cube_rotation"]
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    result = np.concatenate((
        normalize(state["joint_positions"], joint_bounds[:, 0], joint_bounds[:, 1]),
        normalize(state["eef_xyz"], np.array(control["eef_low_m"]), np.array(control["eef_high_m"])),
        normalize(cube, np.array([.10, -.18, -.03]), np.array([.46, .18, .20])),
        (cube - state["eef_xyz"]) / .25,
        (np.array([.39, 0.]) - cube[:2]) / .25,
        np.array([np.sin(4 * yaw), np.cos(4 * yaw)]),
        previous_action,
        np.array([2 * min(state["time_s"] / 30., 1.) - 1.]),
    ))
    if result.shape != (SIZE,) or not np.all(np.isfinite(result)):
        raise RuntimeError("Observation must be a finite 26-vector")
    return np.clip(result, -1., 1.).astype(np.float32)
