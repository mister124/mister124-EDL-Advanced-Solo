"""Contact/relative-pose diagnosis on failed development mission cases.

Compare the unchanged waypoint policy, fixed transport wrist targets, and
twice-duration smooth transport. Replayed failures are development data, not
an independent validation success rate. Physics and default control stay fixed.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edl_advanced.target_candidate import WorldTargetCandidate
from scripts.check_candidate_mission import CandidateMission, MissionFinished


class ContactCandidate(WorldTargetCandidate):
    debug_stage = ""
    trace_all_transport = False

    def reset(self, **kwargs):
        self.contact_trace = []
        self.contact_tick = 0
        self.last_loaded = None
        self.unsafe_event_steps = 0
        self.debug_stage = ""
        return super().reset(**kwargs)

    def _observe_task(self, state):
        super()._observe_task(state)
        self.unsafe_event_steps += int(state["unsafe_collision"])
        selected = self.debug_stage in ("close", "lift", "hold_lift", "tighten_in_air", "transport_1", "transport_2")
        selected |= self.trace_all_transport and self.debug_stage.startswith("transport_")
        if not selected:
            return
        self.contact_tick += 1
        loaded = bool(state["both_jaws_loaded"])
        changed = loaded != self.last_loaded
        self.last_loaded = loaded
        if self.contact_tick % 5 and not changed:
            return
        body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper"))
        rotation = self.data.xmat[body].reshape(3, 3)
        local_shaft = self.model.site_pos[self.eef].copy()
        local_shaft /= np.linalg.norm(local_shaft)
        axis = rotation @ local_shaft
        contacts = []
        for contact in self.data.contact:
            a, b = int(contact.geom1), int(contact.geom2)
            if self.cube not in (a, b):
                continue
            other = b if a == self.cube else a
            if other not in self.fixed | self.moving:
                continue
            contacts.append({"jaw": "fixed" if other in self.fixed else "moving",
                             "point_gripper_m": (rotation.T @ (contact.pos - self.data.xpos[body])).tolist(),
                             "distance_m": float(contact.dist)})
        self.contact_trace.append({
            "time_s": state["time_s"], "stage": self.debug_stage,
            "both_jaws_loaded": loaded,
            "fixed_force_n": state["fixed_jaw_force_n"], "moving_force_n": state["moving_jaw_force_n"],
            "cube_gripper_xyz_m": (rotation.T @ (state["cube_xyz"] - self.data.xpos[body])).tolist(),
            "cube_gripper_rotation": (rotation.T @ state["cube_rotation"]).tolist(),
            "shaft_axis_world": axis.tolist(),
            "cube_clearance_m": state["clearance_m"], "floor_contact": bool(state["floor_contact"]),
            "joint_positions_rad": state["joint_positions"].tolist(),
            "contacts": contacts,
        })


class ContactMission(CandidateMission):
    def __init__(self, env, pose, variant):
        self.variant = variant
        self.transport_wrist = None
        super().__init__(env, pose)

    def solve_point(self, target, axis_target, local, seed):
        target = np.asarray(target).copy()
        if not self.stages and abs(target[2] - .014) < 1e-9:
            if self.variant == "deeper_grasp_2mm":
                target[2] -= .002
            elif self.variant == "deeper_grasp_4mm":
                target[2] -= .004
        return super().solve_point(target, axis_target, local, seed)

    def wrist_goal(self, target, name):
        if self.variant == "fixed_transport_wrist" and name.startswith("transport"):
            if self.transport_wrist is None:
                self.transport_wrist = self.data.qpos[self.qadr[3:5]].copy()
            return self.transport_wrist.copy()
        return super().wrist_goal(target, name)

    def move(self, target, seconds, name):
        self.env.debug_stage = name
        self.smooth = self.variant == "slow_smooth_transport" and name.startswith("transport")
        duration = seconds * 2 if self.smooth else seconds
        return super().move(target, duration, name)


def trial(pose, seed, variant):
    env = ContactCandidate()
    mission = None
    reason = ""
    try:
        mission = ContactMission(env, pose, variant)
        mission.run_pick_place(*pose)
    except (MissionFinished, RuntimeError, ValueError) as exc:
        reason = str(exc)
    finally:
        env.close()
    return {"seed": seed, "initial_pose": pose, "variant": variant,
            "success": bool(env.monitor.success), "reason": reason, "time_s": float(env.data.time),
            "grasped": env.monitor.grasped, "lifted": env.monitor.lifted,
            "hold_elapsed_s": env.monitor.hold_elapsed_s,
            "unsafe_event_steps": env.unsafe_event_steps,
            "stages": mission.stages if mission else [],
            "control_trace": mission.control_trace if mission else [],
            "contact_trace": env.contact_trace}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["baseline", "fixed_transport_wrist", "slow_smooth_transport"],
                        choices=["baseline", "fixed_transport_wrist", "slow_smooth_transport", "deeper_grasp_2mm", "deeper_grasp_4mm"])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; choose a new path")
    source = json.loads(args.source_report.read_text(encoding="utf-8"))
    failed = [r for r in source["trials"] if not r["success"]]
    if not failed:
        parser.error("Source report has no failed cases")
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for case in failed:
            for variant in args.variants:
                print(f"seed={case['seed']} variant={variant}", flush=True)
                row = trial(case["initial_pose"], case["seed"], variant)
                results.append(row)
                print(f"success={row['success']} reason={row['reason']} time={row['time_s']:.3f}", flush=True)
        json.dump({
            "diagnostic_only": True, "rl_policy_used": False,
            "scope": "Failed-case development comparison; no independent success-rate claim",
            "source_report": str(args.source_report),
            "contact_sampling": "Every 5 physics steps (10ms) plus changes in bilateral loading, selected grasp/early transport stages only",
            "physics_parameters_changed": False, "trials": results,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ["scripts/check_failed_grasp_contacts.py", "scripts/check_candidate_mission.py",
                                           "scripts/test_pick_place.py", "scripts/test_grasp.py",
                                           "edl_advanced/target_candidate.py", "edl_advanced/control_candidate.py",
                                           "edl_advanced/env.py", "edl_advanced/task.py", "configs/advanced.json"]},
        }, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
