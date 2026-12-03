"""Baseline distances vs additional potential shaping, with shared terminal rewards."""

import numpy as np


def potentials(state):
    reach = float(np.linalg.norm(state["eef_xyz"] - state["cube_xyz"]))
    goal = float(np.linalg.norm(state["cube_xyz"][:2] - np.array([.39, 0.])))
    baseline = -2.0 * reach - 4.0 * goal
    rotation = state["cube_rotation"]
    cube_yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    finger_yaw = state["gripper_yaw_rad"]
    alignment = .5 * (1. + np.cos(4. * (cube_yaw - finger_yaw)))
    extra = (
        .5 * float(np.exp(-reach / .05)) * alignment
        + 1.5 * float(state["both_jaws_loaded"]) * float(np.clip(state["clearance_m"] / .04, 0., 1.))
        + 1.0 * float(state["lifted_history"]) * float(np.exp(-goal / .06))
        + 1.0 * float(state["placement_candidate"])
    )
    return baseline, float(extra)


def compute(before, after, action, *, variant, gamma, config, terminated, success, failure):
    if variant not in ("baseline", "improved"):
        raise ValueError("Unknown reward variant")
    b0, e0 = potentials(before)
    b1, e1 = potentials(after)
    # Zero potential only on true terminal states. Time-limit truncations retain
    # the next-state potential, matching SAC's time-limit bootstrapping.
    if terminated:
        b1 = e1 = 0.
    terms = {
        "distance_potential": gamma * b1 - b0,
        "stage_potential": gamma * e1 - e0 if variant == "improved" else 0.,
        "success": float(config["success"]) if success else 0.,
        "failure": float(config["failure"]) if failure else 0.,
        "step_cost": float(config["step_cost"]),
        "action_cost": -float(config["action_cost"]) * float(np.mean(np.square(action))),
        "ik_rejection": float(config["ik_rejection_cost"]) if after["ik_rejected"] else 0.,
        "collision": float(config["collision_cost"]) if after["unsafe_collision"] else 0.,
    }
    total = float(sum(terms.values()))
    if not np.isfinite(total):
        raise RuntimeError("Non-finite reward")
    return total, terms
