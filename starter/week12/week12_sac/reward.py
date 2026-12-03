"""Design the reward from the positions before and after one action."""

import numpy as np


def week12_reward(step: dict) -> tuple[float, dict[str, float]]:
    """Return the total reward and the scores that make up that total.

    before / after contain eef_xyz (gripperframe), tip_xyz (moving_fingertip),
    green_xyz and blue_xyz (cube centers). All are XYZ arrays in base_link,
    in meters. Action is the normalized XYZ request, not displacement.
    success and failure are booleans determined by the environment.
    """
    # TODO 1 — step의 before·after 좌표로 유도하고 싶은 행동에 점수를 준다.
    # 성공·실패 점수와 항목 이름을 정하고, 합계와 항목 사전을 반환한다.
    raise NotImplementedError("TODO 1")
