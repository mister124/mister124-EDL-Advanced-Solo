"""Record one actual simulated control step for explaining B's baseline reward."""

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edl_advanced.env import AdvancedEnv
from edl_advanced.reward import potentials


def main():
    env = AdvancedEnv(reward_variant="baseline")
    try:
        _, reset = env.reset(seed=42, options={"cube_pose": [.30, 0., 0.]})
        before = env._state()
        action = np.array([1., 0., 0., 0., 0., 1.], dtype=np.float32)
        _, reward, terminated, truncated, info = env.step(action)
        after = env._state()
        result = {
            "description": "Explanation-only fixed action; separate from the running SAC experiment",
            "environment_version": info["environment_version"],
            "initial_cube_pose": reset["initial_cube_pose"],
            "action": action.tolist(), "elapsed_s": info["elapsed_s"],
            "reach_distance_before_m": float(np.linalg.norm(before["eef_xyz"] - before["cube_xyz"])),
            "reach_distance_after_m": float(np.linalg.norm(after["eef_xyz"] - after["cube_xyz"])),
            "goal_distance_before_m": float(np.linalg.norm(before["cube_xyz"][:2] - [.39, 0.])),
            "goal_distance_after_m": float(np.linalg.norm(after["cube_xyz"][:2] - [.39, 0.])),
            "phi_before": potentials(before)[0], "phi_after": potentials(after)[0],
            "gamma": env.config["training"]["gamma"],
            "reward_terms": info["reward_terms"], "reward": reward,
            "terminated": terminated, "truncated": truncated,
        }
        path = ROOT / "runs/checks/reward_step_example.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
