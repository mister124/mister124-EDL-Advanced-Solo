"""Regression checks on the FK of the actual bounded candidate command."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace

import mujoco
import numpy as np

from edl_advanced.control_candidate import BoundedControlCandidate
from edl_advanced.env import AdvancedEnv
from edl_advanced.env import ENVIRONMENT_VERSION
from edl_advanced.evaluate import check_policy_interface


def command_position(env, command):
    data = mujoco.MjData(env.model)
    data.qpos[:] = env.data.qpos
    data.qpos[env.qadr] = command
    mujoco.mj_forward(env.model, data)
    return data.site_xpos[env.eef].copy()


class CandidateControlTests(unittest.TestCase):
    def test_bounded_mission_matches_training_step_without_world_anchor(self):
        from scripts.check_bounded_mission import BoundedMission
        from edl_advanced.environment_factory import make_environment

        env, reference = make_environment("bounded"), make_environment("bounded")
        try:
            pose = [.3, 0., 0.]
            mission = BoundedMission(env, pose)
            reference.reset(seed=12000, options={"cube_pose": pose})
            self.assertFalse(hasattr(env, "target_anchor"))
            target = env.data.qpos[env.qadr].copy()
            with patch.object(env, "step", wraps=env.step) as step:
                mission.move(target, .05, "hold_probe")
            self.assertEqual(step.call_count, 1)
            action = step.call_args.args[0]
            self.assertEqual(action.shape, (6,))
            self.assertTrue(np.all(np.abs(action) <= 1.))
            reference.step(action)
            np.testing.assert_array_equal(env.data.qpos, reference.data.qpos)
            np.testing.assert_array_equal(env.data.qvel, reference.data.qvel)
            self.assertAlmostEqual(env.data.time, .05)
            self.assertEqual(env.interface_signature, reference.interface_signature)
            self.assertEqual(mission.control_trace[0]["stage"], "hold_probe")
        finally:
            env.close(); reference.close()

    def test_hybrid_planner_uses_alignment_only_for_initial_grasp(self):
        from scripts.check_failed_grasp_contacts import ContactCandidate
        from scripts.check_yaw_aligned_grasp import AlignedMission
        from scripts.check_hybrid_grasp import HybridMission
        from scripts.test_pick_place import PickPlaceDiagnostic

        env = ContactCandidate()
        try:
            mission = HybridMission(env, [.3, 0., .8], grasp_height=.012)
            args = (np.array([.28, 0., .014]), np.array([0., 0., -1.]), np.zeros(3), np.zeros(5))
            answer = (np.zeros(5), 0., 0.)
            with patch.object(AlignedMission, "solve_point", return_value=answer) as aligned, \
                 patch.object(PickPlaceDiagnostic, "solve_point", return_value=answer) as original:
                mission.solve_point(*args)
                self.assertEqual(aligned.call_count, 1)
                self.assertEqual(original.call_count, 0)
                self.assertAlmostEqual(aligned.call_args.args[0][2], .012)
                self.assertAlmostEqual(args[0][2], .014)
                mission.stages.append({"name": "approach"})
                mission.solve_point(*args)
                self.assertEqual(aligned.call_count, 1)
                self.assertEqual(original.call_count, 1)
                self.assertAlmostEqual(original.call_args.args[1][2], .014)
        finally:
            env.close()

    def test_heading_relaxation_is_postgrasp_bounded_and_restores_on_failure(self):
        from scripts.check_failed_grasp_contacts import ContactCandidate
        from scripts.check_yaw_aligned_grasp import AlignedMission, wrap

        env = ContactCandidate()
        try:
            mission = AlignedMission(env, [.3, .03, .8], relax_heading=True)
            initial = mission.closing_heading
            args = (np.array([.38, 0., .04]), np.array([0., 0., -1.]), np.zeros(3), np.zeros(5))
            with patch.object(mission, "_solve_fixed_heading", return_value=(np.zeros(5), .1, .1)) as solve:
                mission.solve_point(*args)
                self.assertEqual(solve.call_count, 1)
            mission.stages.append({"name": "transport_1"})
            attempted = []
            def failed(*unused):
                attempted.append(mission.closing_heading)
                return np.zeros(5), .1, .1
            with patch.object(mission, "_solve_fixed_heading", side_effect=failed):
                mission.solve_point(*args)
            self.assertGreater(len(attempted), 1)
            self.assertTrue(all(abs(wrap(a - initial)) <= np.deg2rad(30) + 1e-12 for a in attempted))
            self.assertEqual(mission.closing_heading, initial)
            self.assertEqual(mission.heading_history, [])
        finally:
            env.close()

    def test_face_grasp_plan_is_quarter_turn_symmetric(self):
        from scripts.check_yaw_aligned_grasp import grasp_plan

        pose = [.3, .03, .8]
        xy, heading = grasp_plan(pose)
        radial = np.array(pose[:2]) / np.linalg.norm(pose[:2])
        normal = np.array([np.cos(heading), np.sin(heading)])
        self.assertGreaterEqual(normal @ radial, np.cos(np.pi / 4) - 1e-12)
        self.assertAlmostEqual(np.linalg.norm(np.array(pose[:2]) - xy), .015)
        for turns in (1, 2, 3):
            other_xy, other_heading = grasp_plan([*pose[:2], pose[2] + turns * np.pi / 2])
            np.testing.assert_allclose(other_xy, xy, atol=1e-12)
            np.testing.assert_allclose([np.cos(other_heading), np.sin(other_heading)], normal, atol=1e-12)

    def test_yaw_planner_errors_match_fk_of_returned_joint_pose(self):
        from scripts.check_failed_grasp_contacts import ContactCandidate
        from scripts.check_yaw_aligned_grasp import AlignedMission, wrap

        env = ContactCandidate()
        try:
            mission = AlignedMission(env, [.3, .03, 1.016])
            target = np.array([.28, .03, .014])
            local = env.model.site_pos[env.eef].copy()
            q, pe, ae = mission.solve_point(target, np.array([0., 0., -1.]), local,
                                            np.array([.1, .56668, -.31017, 1.2339, .02107]))
            probe = mujoco.MjData(env.model)
            probe.qpos[:] = env.data.qpos
            probe.qpos[env.qadr[:5]] = q
            mujoco.mj_forward(env.model, probe)
            rotation = probe.xmat[mission.gripper_body].reshape(3, 3)
            point = probe.xpos[mission.gripper_body] + rotation @ local
            expected = np.r_[mission.aligned_xy, target[2]]
            self.assertAlmostEqual(pe, float(np.linalg.norm(expected - point)), places=10)
            heading_error = abs(wrap(mission.closing_heading - np.arctan2(rotation[1, 0], rotation[0, 0])))
            vertical_error = abs(-1. - float((rotation @ mission.shaft_local)[2]))
            self.assertAlmostEqual(ae, max(heading_error, vertical_error), places=10)
            self.assertTrue(np.all(q >= env.bounds[:5, 0]) and np.all(q <= env.bounds[:5, 1]))
        finally:
            env.close()

    def test_depth_variant_changes_only_pregrasp_waypoint(self):
        from scripts.check_candidate_mission import CandidateMission
        from scripts.check_failed_grasp_contacts import ContactCandidate, ContactMission

        env = ContactCandidate()
        try:
            mission = ContactMission(env, [.3, 0., 0.], "deeper_grasp_2mm")
            with patch.object(CandidateMission, "solve_point", return_value=(np.zeros(5), 0., 0.)) as solve:
                mission.solve_point(np.array([.28, 0., .014]), np.array([0., 0., -1.]), np.zeros(3), np.zeros(5))
                self.assertAlmostEqual(solve.call_args.args[0][2], .012)
                mission.solve_point(np.array([.28, 0., .05]), np.array([0., 0., -1.]), np.zeros(3), np.zeros(5))
                self.assertAlmostEqual(solve.call_args.args[0][2], .05)
                mission.stages.append({"name": "approach"})
                mission.solve_point(np.array([.28, 0., .014]), np.array([0., 0., -1.]), np.zeros(3), np.zeros(5))
                self.assertAlmostEqual(solve.call_args.args[0][2], .014)
        finally:
            env.close()

    def test_contact_logging_preserves_dynamics_and_transport_wrist_target(self):
        from edl_advanced.target_candidate import WorldTargetCandidate
        from scripts.check_failed_grasp_contacts import ContactCandidate, ContactMission

        base, logged = WorldTargetCandidate(), ContactCandidate()
        try:
            base.reset(seed=12000, options={"cube_pose": [.3, 0., 0.]})
            logged.reset(seed=12000, options={"cube_pose": [.3, 0., 0.]})
            logged.debug_stage = "close"
            action = np.array([0., 0., 0., 0., 0., -.8461538], dtype=np.float32)
            base.step(action)
            logged.step(action)
            np.testing.assert_array_equal(base.data.qpos, logged.data.qpos)
            np.testing.assert_array_equal(base.data.qvel, logged.data.qvel)
            self.assertGreater(len(logged.contact_trace), 0)
            self.assertEqual(np.asarray(logged.contact_trace[0]["cube_gripper_rotation"]).shape, (3, 3))
            logged.trace_all_transport = True
            logged.debug_stage = "transport_4"
            base.step(action)
            logged.step(action)
            np.testing.assert_array_equal(base.data.qpos, logged.data.qpos)
            self.assertEqual(logged.contact_trace[-1]["stage"], "transport_4")
            mission = ContactMission(logged, [.3, 0., 0.], "fixed_transport_wrist")
            target = logged.data.qpos[logged.qadr].copy()
            target[3:5] += [.2, .1]
            first = mission.wrist_goal(target, "transport_1")
            target[3:5] += [.1, .1]
            np.testing.assert_array_equal(mission.wrist_goal(target, "transport_2"), first)
            np.testing.assert_array_equal(mission.wrist_goal(target, "lower_0.035"), target[3:5])
        finally:
            base.close()
            logged.close()

    def test_robustness_rejection_injection_preserves_anchor_then_recovers(self):
        from scripts.check_candidate_robustness import StressCandidate, replay

        env = StressCandidate()
        try:
            env.reset(seed=20010)
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            initial = snapshot.site_xpos[env.eef].copy()
            result = replay(env, snapshot, 0, -1, fault="reject", steps=6)
            self.assertEqual(result["completed_steps"], 6)
            for sample in result["samples"][:3]:
                self.assertTrue(sample["fault_active"])
                self.assertTrue(sample["ik_rejected"])
                np.testing.assert_array_equal(sample["anchor_xyz_m"], initial)
            self.assertTrue(result["accepted_after_fault"])
            self.assertFalse(env.inject_rejection)
            self.assertEqual(snapshot.time, 0.)
        finally:
            env.close()

    def test_whole_mission_adapter_uses_candidate_steps_and_shared_monitor(self):
        from edl_advanced.target_candidate import WorldTargetCandidate
        from scripts.check_candidate_mission import CandidateMission

        env = WorldTargetCandidate()
        try:
            mission = CandidateMission(env, [.3, 0., 0.])
            self.assertIs(mission.data, env.data)
            self.assertIs(mission.monitor, env.monitor)
            with patch.object(env, "step", wraps=env.step) as step:
                mission.stage(env.data.qpos[env.qadr].copy(), .1, "adapter_check")
            self.assertEqual(step.call_count, 2)
            self.assertEqual(len(mission.control_trace), 2)
            self.assertAlmostEqual(env.data.time, .1)
            for row in mission.control_trace:
                self.assertEqual(len(row["action"]), 6)
                self.assertTrue(np.all(np.abs(row["action"]) <= 1.))
            np.testing.assert_array_equal(env.previous_action, mission.control_trace[-1]["action"])
            smooth = CandidateMission(env, [.3, 0., 0.], smooth=True)
            target = env.data.qpos[env.qadr].copy()
            target[3] += .1
            smooth.stage(target, .2, "smooth_check")
            trace = smooth.control_trace
            self.assertFalse(np.allclose(trace[0]["tracked_waypoint_xyz_m"], trace[0]["desired_eef_xyz_m"]))
            np.testing.assert_allclose(trace[-1]["tracked_waypoint_xyz_m"], trace[-1]["desired_eef_xyz_m"], atol=1e-12)
        finally:
            env.close()

    def test_world_target_preview_does_not_integrate_twice_and_reset_clears_state(self):
        from edl_advanced.target_candidate import WorldTargetCandidate

        env, old = WorldTargetCandidate(), BoundedControlCandidate()
        try:
            env.reset(seed=20010)
            initial = env.target_anchor.copy()
            action = np.array([-1., 0., 0., 0., 0., 1.], dtype=np.float32)
            first = env._command(action)
            pending = env._pending_target.copy()
            second = env._command(action)
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(env.target_anchor, initial)
            env.step(action)
            np.testing.assert_allclose(env.target_anchor, pending, atol=1e-12)
            self.assertNotEqual(env.interface_signature, old.interface_signature)
            policy = SimpleNamespace(environment_version=ENVIRONMENT_VERSION,
                                     interface_signature=old.interface_signature)
            with self.assertRaisesRegex(ValueError, "signature mismatch"):
                check_policy_interface(policy, env)
            env.reset(seed=20010)
            np.testing.assert_array_equal(env.target_anchor, initial)
            self.assertIsNone(env._pending_target)
        finally:
            env.close()
            old.close()

    def test_world_target_rejection_and_lead_gate_do_not_accumulate_new_xyz(self):
        from edl_advanced.target_candidate import WorldTargetCandidate

        env = WorldTargetCandidate()
        try:
            env.reset(seed=20010)
            initial = env.target_anchor.copy()
            action = np.array([1., 0., 0., 0., 0., 1.], dtype=np.float32)
            with patch.object(env, "_command_fk_error", return_value=1.):
                env.step(action)
            self.assertTrue(env.ik_rejected)
            np.testing.assert_array_equal(env.target_anchor, initial)
            self.assertIsNone(env._pending_target)
            env.target_anchor = env.data.site_xpos[env.eef].copy() + [.02, 0., 0.]
            far = env.target_anchor.copy()
            with patch.object(env, "_solve_arm", wraps=env._solve_arm) as solve:
                env._command(action)
            self.assertTrue(env.target_lead_limited)
            np.testing.assert_array_equal(env.target_anchor, far)
            for call in solve.call_args_list:
                self.assertLessEqual(call.args[0][0], far[0] + 1e-12)
        finally:
            env.close()

    def test_gripper_transport_phase_switches_and_keeps_world_reference(self):
        from scripts.check_gripper_transport import TransportV2, replay_transport

        env = TransportV2()
        try:
            env.reset(seed=20010)
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            original = snapshot.qpos.copy()
            result = replay_transport(env, snapshot, .0, wrist=False, steps=27)
            samples = result["samples"]
            self.assertEqual([s["phase"] for s in samples], ["close"] * 5 + ["move"] * 20 + ["hold"] * 2)
            start = np.array(samples[4]["world_reference_xyz_m"])
            expected = start.copy()
            for _ in range(20):
                expected = np.clip(expected + [.002, -.001, 0.],
                                   env.control["eef_low_m"], env.control["eef_high_m"])
            np.testing.assert_allclose(samples[24]["world_reference_xyz_m"], expected, atol=1e-12)
            np.testing.assert_array_equal(samples[24]["world_reference_xyz_m"], samples[-1]["world_reference_xyz_m"])
            np.testing.assert_allclose(samples[25]["arm_target_rad"], samples[26]["arm_target_rad"], atol=1e-12)
            self.assertEqual(len(result["physics_force_trace"]), 27 * env.control["frame_skip"])
            np.testing.assert_array_equal(snapshot.qpos, original)
        finally:
            env.close()

    def test_grip_comparison_changes_only_gripper_and_records_physics_forces(self):
        from scripts.check_gripper_hold import GripV2, replay_grip

        env = GripV2()
        try:
            env.reset(seed=20010)
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            positions, controls = snapshot.qpos.copy(), snapshot.ctrl.copy()
            for grip in (.08, .0):
                result = replay_grip(env, snapshot, grip, steps=2)
                self.assertEqual(len(result["physics_force_trace"]), 2 * env.control["frame_skip"])
                self.assertIsNone(result["mean_fixed_force_after_025s_n"])
                self.assertAlmostEqual(result["samples"][-1]["gripper_target_rad"], grip, places=7)
                for sample in result["samples"]:
                    np.testing.assert_allclose(sample["arm_target_rad"], controls[env.actuators[:5]],
                                               atol=1e-12, rtol=0)
            with self.assertRaisesRegex(ValueError, "finite"):
                replay_grip(env, snapshot, float("nan"), steps=2)
            np.testing.assert_array_equal(snapshot.qpos, positions)
            np.testing.assert_array_equal(snapshot.ctrl, controls)
        finally:
            env.close()

    def test_drift_modes_keep_distinct_fixed_targets_and_reject_motion(self):
        from scripts.check_hold_drift import HoldV2, replay

        env = HoldV2()
        try:
            env.reset(seed=20010)
            env.step(np.array([0., 0., 0., .2, 0., 1.]))
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            positions, controls = snapshot.qpos.copy(), snapshot.ctrl.copy()
            self.assertGreater(np.linalg.norm(controls[env.actuators[:5]] - positions[env.qadr[:5]]), 1e-5)
            measured = replay(env, snapshot, "latch_measured", steps=3)
            previous = replay(env, snapshot, "previous_target", steps=3)
            for result, expected in ((measured, positions[env.qadr[:5]]),
                                     (previous, controls[env.actuators[:5]])):
                for sample in result["samples"]:
                    np.testing.assert_allclose(sample["arm_target_rad"], expected, atol=1e-12, rtol=0)
                self.assertAlmostEqual(result["samples"][-1]["elapsed_s"], .15)
            self.assertNotEqual(measured["interface_signature"], previous["interface_signature"])
            retained_grip = replay(env, snapshot, "previous_target", steps=3,
                                   gripper_source="previous_target")
            self.assertEqual(retained_grip["gripper_target_source"], "previous_target")
            self.assertAlmostEqual(env.data.ctrl[env.actuators[-1]], controls[env.actuators[-1]], places=7)
            with self.assertRaisesRegex(ValueError, "zero arm/wrist"):
                env._command(np.array([0., 0., 0., .1, 0., 1.]))
            np.testing.assert_array_equal(snapshot.qpos, positions)
            np.testing.assert_array_equal(snapshot.ctrl, controls)
        finally:
            env.close()

    def test_matched_wrist_requests_have_same_physics_across_limits(self):
        import copy
        from edl_advanced.env import load_config
        from scripts.check_wrist_rollout import ObservedBounded, rollout

        config = load_config()
        half = copy.deepcopy(config)
        half["control"]["wrist_scale_rad"] = [.05, .05]
        first, second = ObservedBounded(config=config), ObservedBounded(config=half)
        try:
            first.reset(seed=20010)
            snapshot = mujoco.MjData(first.model)
            mujoco.mj_copyData(snapshot, first.model, first.data)
            original = snapshot.qpos.copy()
            result1 = rollout(first, snapshot, "matched_flex")
            result2 = rollout(second, snapshot, "matched_flex")
            self.assertNotEqual(first.interface_signature, second.interface_signature)
            self.assertEqual(result1["completed_steps"], 20)
            self.assertEqual(result2["completed_steps"], 20)
            self.assertAlmostEqual(result1["samples"][-1]["elapsed_s"], 1.)
            np.testing.assert_allclose(first.data.qpos, second.data.qpos, rtol=0, atol=1e-12)
            np.testing.assert_allclose(first.data.qvel, second.data.qvel, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(snapshot.qpos, original)
        finally:
            first.close()
            second.close()

    def test_wrist_settling_holds_one_command_and_preserves_snapshot(self):
        from scripts.check_wrist_tracking import track

        env = BoundedControlCandidate()
        try:
            env.reset(seed=20010)
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            original = snapshot.qpos.copy()
            result = track(env, snapshot, np.array([0., 0., 0., .25, 0., .123456789]),
                           times=(.05, .10))
            np.testing.assert_allclose(env.data.ctrl[env.actuators], result["command_rad"],
                                       rtol=0, atol=1e-12)
            np.testing.assert_array_equal(snapshot.qpos, original)
            self.assertEqual(snapshot.time, 0.)
            self.assertAlmostEqual(result["samples"][0]["elapsed_s"], .05)
            self.assertAlmostEqual(result["samples"][1]["elapsed_s"], .10)
        finally:
            env.close()

    def test_sweep_replays_same_physical_state_without_mutating_snapshot(self):
        from scripts.check_control_sweep import probe

        env = BoundedControlCandidate()
        try:
            env.reset(seed=20010)
            env.step(np.array([-1., 0., 0., 0., 0., 1.]))
            snapshot = mujoco.MjData(env.model)
            mujoco.mj_copyData(snapshot, env.model, env.data)
            positions, velocities, controls = (snapshot.qpos.copy(), snapshot.qvel.copy(),
                                                snapshot.ctrl.copy())
            action = np.array([1., -1., 1., -.5, .5, 1.])
            first = probe(env, snapshot, action)
            second = probe(env, snapshot, action)
            self.assertEqual(first, second)
            np.testing.assert_array_equal(snapshot.qpos, positions)
            np.testing.assert_array_equal(snapshot.qvel, velocities)
            np.testing.assert_array_equal(snapshot.ctrl, controls)
            self.assertAlmostEqual(snapshot.time, .05)
            self.assertAlmostEqual(first["physics_elapsed_s"], .05)
        finally:
            env.close()

    def test_reproduced_post_clip_error_is_checked_on_final_command(self):
        base = AdvancedEnv()
        candidate = BoundedControlCandidate()
        try:
            action = np.array([-1., 0., 0., 0., 0., 1.], dtype=np.float32)
            base.reset(seed=20010)
            original = base.data.site_xpos[base.eef].copy()
            target = original + action[:3] * base.control["position_scale_m"]
            old_command = base._command(action)
            self.assertFalse(base.ik_rejected)
            self.assertGreater(np.linalg.norm(command_position(base, old_command) - target), .01)
            candidate.reset(seed=20010)
            current = candidate.data.qpos[candidate.qadr].copy()
            new_command = candidate._command(action)
            self.assertFalse(candidate.ik_rejected)
            actual = command_position(candidate, new_command)
            self.assertLessEqual(np.linalg.norm(actual - candidate.accepted_target), .003)
            self.assertLess(actual[0], original[0])
            self.assertTrue(np.all(np.abs(new_command[:3] - current[:3]) <= .18 + 1e-10))
        finally:
            base.close()
            candidate.close()

    def test_reported_solver_error_cannot_bypass_command_fk_check(self):
        env = BoundedControlCandidate()
        try:
            env.reset(seed=20010)
            current = env.data.qpos[env.qadr].copy()
            with patch.object(env, "_solve_arm", return_value=(env.bounds[:3, 1].copy(), 0.)):
                command = env._command(np.array([1., 0., 0., 0., 0., 1.]))
            self.assertTrue(env.ik_rejected)
            np.testing.assert_allclose(command[:5], current[:5])
        finally:
            env.close()

    def test_candidate_signature_and_short_rollout(self):
        base = AdvancedEnv()
        env = BoundedControlCandidate()
        try:
            self.assertNotEqual(base.interface_signature, env.interface_signature)
            old_policy = SimpleNamespace(environment_version=ENVIRONMENT_VERSION,
                                         interface_signature=base.interface_signature)
            with self.assertRaisesRegex(ValueError, "signature mismatch"):
                check_policy_interface(old_policy, env)
            obs, _ = env.reset(seed=42)
            rng = np.random.default_rng(42)
            for _ in range(20):
                obs, reward, terminated, truncated, _ = env.step(rng.uniform(-1, 1, 6).astype(np.float32))
                self.assertTrue(np.all(np.isfinite(obs)))
                self.assertTrue(np.isfinite(reward))
                if terminated or truncated:
                    break
        finally:
            base.close()
            env.close()


if __name__ == "__main__":
    unittest.main()
